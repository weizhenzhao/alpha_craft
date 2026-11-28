#!/usr/bin/env python3
"""概念版 VOTE2 门控 —— 同花顺(THS)数据源版本。与 SC 码版 build_concept_vote2.py 同构。

与旧版的差异:
  成分快照  : data/ths_concept/concept_members_latest.csv (885xxx.TI 周快照, 含北交所)
  票C 价格票: THS 官方概念指数 ret_concept (iFinD 导出, 官方加权口径) 相对 MA60 偏离,
              不再从成分股现算等权指数 —— 官方指数含全成分且与同花顺软件口径一致;
              指数起点晚于概念成立日时, 暖机段从指数首日起算。
  篮子/过气名单: 在旧版基础上按 THS 命名补齐 (猴痘概念/中俄贸易概念);
              另加 THS 特有的自贸区地域细分与「B股」通道板。
  输出      : data/ths_concept/concept_vote2_daily_ths.parquet + concept_gate_thresholds_ths.csv
              (与旧版同 schema, 供 calibrate_concept_gate_ths.py 标定与仪表盘卡片渲染)

三票不变:
  票A 换手率加速度  z = [diff(MA20-MA60) 的 20 日变化] / 自身 60 日 std, 开 >+0.3σ 关 <-0.3σ
  票B 成交额加速度  成交额/MA60-1 再做同样的 diff 与 20 日变化, ±0.3σ
  票C 价格趋势      (价格指数 - MA60) / MA60 的 60 日 std, ±0.5σ

口径:
  换手率 = 成分成交额 / 成分总市值 (中证全指日频, csi_all_jq_stock_daily.csv)
  成交额 = 成分成交额之和
  价格   = THS 官方概念指数 (ret_concept 连乘, 起点 100; 与旧版等权指数同为累计净值口径)

用法:
  python3 scripts/build_concept_vote2_ths.py [--force]      # 全量重建
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JQ = ROOT / "data" / "jq_extra"
THS = ROOT / "data" / "ths_concept"
OUT = THS / "concept_vote2_daily_ths.parquet"
THR_CSV = THS / "concept_gate_thresholds_ths.csv"
START = "2023-06-01"        # 三票 MA60/MA20 + 60日std 暖机需要约半年历史
GATE_VSTART = "2025-01-01"  # 仪表盘展示起点 (与 SC 版 GATE_VSTART 对齐)
MIN_N = 5

# 通道/资格篮子，不是题材。计算仍保留，挑选热门概念时排除。
# THS 命名与 JQ 有差异: 「转融券标的」在 THS 不存在; 自贸区在 THS 拆成多个地域细分。
BASKETS = {
    "融资融券", "沪股通", "深股通", "MSCI概念",
    "国企改革", "央企国企改革", "上海国企改革", "深圳国企改革", "央企改革",
    "一带一路", "乡村振兴", "数字乡村", "专精特新",
    # THS 特有: 自贸区地域细分 (旧版只有「粤港澳自贸区」一个)
    "上海自贸区", "广东自贸区", "海南自贸区", "福建自贸区", "天津自贸区",
    "黑龙江自贸区", "中韩自贸区",
    "B股", "ST板块", "次新股", "新股与次新股", "核准制次新股", "注册制次新股", "科创次新股",
    "标普道琼斯A股",
}
STALE_NAMES = {
    "禽流感", "超级真菌", "口罩", "新冠检测", "猴痘概念", "肝炎概念", "方舱医院", "血氧仪",
    "抗病毒面料", "熊去氧胆酸", "核污染防治", "流感", "青蒿素",
    "俄乌冲突概念", "中俄贸易概念", "杭州亚运会", "世界杯", "迪士尼", "可燃冰",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hyst(z: pd.Series, thr: float) -> pd.Series:
    """z 上穿 +thr 开、下破 -thr 关；NaN 保持原状态，初始关。"""
    out = np.zeros(len(z), dtype=bool)
    st = False
    for i, v in enumerate(z.to_numpy(dtype=float)):
        if np.isnan(v):
            out[i] = st
            continue
        if not st and v > thr:
            st = True
        elif st and v < -thr:
            st = False
        out[i] = st
    return pd.Series(out, index=z.index)


def load_universe(codes6: set[str]) -> pd.DataFrame:
    """读中证全指日频行情，换手率/成交额/收盘价，用于票A/B 与等权收益对照。"""
    path = ROOT / "data" / "csi_all_jq" / "csi_all_jq_stock_daily.csv"
    log("读中证全指日频（成交额/市值/收盘价）")
    df = pd.read_csv(
        path,
        usecols=["代码", "dt", "收盘价(元)", "成交金额(万元)", "总市值(万元)"],
        dtype={"代码": str},
        engine="pyarrow",
    )
    df["dt"] = pd.to_datetime(df["dt"], format="mixed").dt.normalize()
    df = df[df["dt"] >= START]
    df["code6"] = df["代码"].str[:6]
    df = df[df["code6"].isin(codes6)]
    df = df.dropna(subset=["成交金额(万元)", "总市值(万元)", "收盘价(元)"])
    df = df.drop_duplicates(["code6", "dt"], keep="last")
    # 全A表早期「总市值(万元)」实际是亿元（截面中位数几十），后期才是万元。
    med = df.groupby("dt")["总市值(万元)"].transform("median")
    yi = med < 1e5
    n_yi = int(df.loc[yi, "dt"].nunique())
    if n_yi:
        log(f"  市值按亿元的交易日 {n_yi} 天，已 ×10000 换成万元")
        df.loc[yi, "总市值(万元)"] = df.loc[yi, "总市值(万元)"] * 10000
    df = df.sort_values(["code6", "dt"])
    df["ret"] = df.groupby("code6", sort=False)["收盘价(元)"].pct_change() * 100
    log(f"  命中 {len(df):,} 行  {df['code6'].nunique()} 只  "
        f"{df['dt'].min().date()} ~ {df['dt'].max().date()}")
    return df.rename(columns={"成交金额(万元)": "amount_wan", "总市值(万元)": "mcap_wan"})


def load_ths_index(thscodes: set[str]) -> pd.DataFrame:
    """THS 官方概念指数日行情 → (concept_code, dt, ret) 长表，供票C。"""
    p = THS / "ths_concept_daily.csv"
    idx = pd.read_csv(p, engine="pyarrow", usecols=["time", "concept_code", "ret_concept"])
    idx = idx[idx["concept_code"].isin(thscodes)].copy()
    idx["dt"] = pd.to_datetime(idx["time"].astype(str), format="%Y%m%d")
    idx["ret"] = pd.to_numeric(idx["ret_concept"], errors="coerce") * 100.0
    idx = idx.dropna(subset=["ret"])
    return idx[["concept_code", "dt", "ret"]]


def aggregate(mem: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """成分×日频 → 概念日频 (成交额合计/市值合计/等权收益/有效成分数)。"""
    mem = mem.copy()
    mem["code6"] = mem["jq_code"].str[:6]
    m = mem.merge(px, on="code6", how="inner")
    m = m[m["dt"] >= m["start"]]
    g = m.groupby(["concept_code", "dt"], sort=False).agg(
        amount_wan=("amount_wan", "sum"),
        mcap_wan=("mcap_wan", "sum"),
        ret=("ret", "mean"),
        n_used=("code6", "nunique"),
    ).reset_index()
    g["turnover"] = g["amount_wan"] / g["mcap_wan"]
    g.loc[g["n_used"] < MIN_N, ["amount_wan", "mcap_wan", "turnover", "ret"]] = np.nan
    return g


def load_thresholds() -> dict[str, tuple[float, float, float]]:
    """读取 calibrate_concept_gate_ths.py 产出的按概念阈值; 缺失用默认。"""
    if not THR_CSV.exists():
        return {}
    t = pd.read_csv(THR_CSV, encoding="utf-8-sig")
    return {r["concept_code"]: (float(r["thr_turn"]), float(r["thr_amt"]), float(r["thr_price"]))
            for _, r in t.iterrows()}


def apply_gate(g: pd.DataFrame, calendar: pd.DatetimeIndex,
               idx_ret: pd.Series | None,
               thr: tuple[float, float, float] = (0.3, 0.3, 0.5)) -> pd.DataFrame:
    """单概念门控。idx_ret: THS 官方指数日涨幅(%) 序列(按交易日索引); None 则回退等权。"""
    meta = g.iloc[0]
    start = pd.Timestamp(meta["start"])
    s = g.set_index("dt").sort_index()
    lo = min(start, idx_ret.index.min()) if idx_ret is not None and len(idx_ret) else start
    idx = calendar[(calendar >= lo) & (calendar >= s.index.min()) & (calendar <= s.index.max())]
    s = s.reindex(idx)
    amount = s["amount_wan"]
    turn = s["turnover"]
    ret_eq = s["ret"]

    seen = ret_eq.notna().cummax()
    # 票C 价格: THS 官方概念指数 (缺日回退等权收益, 与旧版等权口径不同属预期)
    if idx_ret is not None and len(idx_ret):
        ret_c = idx_ret.reindex(idx).fillna(ret_eq)
    else:
        ret_c = ret_eq
    seen_c = ret_c.notna().cummax()
    growth = (1 + ret_c.fillna(0) / 100).where(seen_c, np.nan)
    price = 100 * growth.cumprod()

    thrA, thrB, thrC = thr
    ma60 = price.rolling(60, min_periods=60).mean()
    t_diff = turn.rolling(20, min_periods=20).mean() - turn.rolling(60, min_periods=60).mean()
    t_dc20 = t_diff - t_diff.shift(20)
    z1 = t_dc20 / t_dc20.rolling(60, min_periods=40).std()
    g1 = hyst(z1, thrA) & z1.notna()

    amt_chg = amount / amount.rolling(60, min_periods=60).mean() - 1
    a_diff = amt_chg.rolling(20, min_periods=20).mean() - amt_chg.rolling(60, min_periods=60).mean()
    a_dc20 = a_diff - a_diff.shift(20)
    z2 = a_dc20 / a_dc20.rolling(60, min_periods=40).std()
    g2 = hyst(z2, thrB) & z2.notna()

    dev = (price - ma60) / ma60.rolling(60, min_periods=40).std()
    g3 = hyst(dev, thrC) & dev.notna()

    vote = g1.astype(int) + g2.astype(int) + g3.astype(int)
    out = pd.DataFrame({
        "date": idx,
        "concept_code": meta["concept_code"],
        "name": meta["name"],
        "concept_size": int(meta["concept_size"]),
        "is_basket": int(meta["name"] in BASKETS or "预增" in str(meta["name"])),
        "is_stale": int(meta["name"] in STALE_NAMES or meta["concept_size"] < 10),
        "n_used": s["n_used"].to_numpy(),
        "amount_yi": (amount / 1e4).to_numpy(),
        "turnover_pct": (turn * 100).to_numpy(),
        "price_idx": price.to_numpy(),
        "z_turn": z1.to_numpy(),
        "z_amt": z2.to_numpy(),
        "z_price": dev.to_numpy(),
        "g_turn": g1.astype("int8").to_numpy(),
        "g_amt": g2.astype("int8").to_numpy(),
        "g_price": g3.astype("int8").to_numpy(),
        "vote": vote.to_numpy(),
    })
    return out


def main() -> None:
    t0 = time.time()
    lst = pd.read_csv(THS / "concept_list.csv", dtype=str)
    mem = pd.read_csv(THS / "concept_members_latest.csv", dtype=str).drop_duplicates(["concept_code", "jq_code"])
    lst["start"] = pd.to_datetime(lst["start_date"])
    size = mem.groupby("concept_code").size().rename("concept_size")
    lst = lst.merge(size, left_on="concept_code", right_index=True, how="inner")
    mem = mem.merge(lst[["concept_code", "name", "start", "concept_size"]], on="concept_code", how="inner")
    codes6 = set(mem["jq_code"].str[:6])
    log(f"概念 {lst.shape[0]} 个, 成分股 {len(codes6)} 只")

    px = load_universe(codes6)
    log(f"指数成分行情 {px['dt'].min().date()} ~ {px['dt'].max().date()}  {px['code6'].nunique()} 只")
    daily = aggregate(mem, px)
    log(f"概念日频 {len(daily):,} 行")

    idx_ret = load_ths_index(set(lst["concept_code"]))
    log(f"THS 概念指数 {idx_ret['concept_code'].nunique()} 个, "
        f"{idx_ret['dt'].min().date()} ~ {idx_ret['dt'].max().date()}")

    calendar = pd.DatetimeIndex(sorted(px["dt"].unique()))
    daily = daily.merge(lst[["concept_code", "name", "start", "concept_size"]], on="concept_code", how="left")
    thr_map = load_thresholds()
    if thr_map:
        log(f"按概念阈值 {len(thr_map)} 组 (calibrate_concept_gate_ths.py)")
    idx_by_code = {c: g.set_index("dt")["ret"].sort_index() for c, g in idx_ret.groupby("concept_code")}
    parts = []
    for code, g in daily.groupby("concept_code", sort=False):
        if g["n_used"].median(skipna=True) < MIN_N:
            continue
        parts.append(apply_gate(g, calendar, idx_by_code.get(code), thr_map.get(code, (0.3, 0.3, 0.5))))
        if len(parts) % 80 == 0:
            log(f"  门控 {len(parts)} 个概念")
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["date", "concept_code"]).reset_index(drop=True)
    for c in ("z_turn", "z_amt", "z_price", "amount_yi", "turnover_pct", "price_idx"):
        out[c] = out[c].astype("float32")
    out.to_parquet(OUT, index=False)
    log(f"写入 {OUT.name}  {len(out):,} 行  用时 {time.time()-t0:.0f}s")
    _report(out)


def _report(out: pd.DataFrame) -> None:
    last = out["date"].max()
    days = sorted(out["date"].unique())
    window = days[-5:]
    cur = out[out["date"] == last].copy()
    recent = out[out["date"].isin(window) & (out["is_basket"] == 0) & (out["is_stale"] == 0)]
    persist = recent.groupby("concept_code")["vote"].apply(lambda s: int((s >= 2).sum()))
    cur = cur[(cur["is_basket"] == 0) & (cur["is_stale"] == 0)].copy()
    cur["hot_days"] = cur["concept_code"].map(persist).fillna(0).astype(int)
    # 上升: 价格票开着, 且近 5 个交易日里至少 3 天三票取二
    rise = cur[(cur["vote"] >= 2) & (cur["g_price"] == 1) & (cur["hot_days"] >= 3)]
    rise = rise.sort_values(["vote", "z_price", "z_amt"], ascending=False)
    print()
    print(f"最新交易日 {pd.Timestamp(last).date()}  可计算概念 {len(cur)} 个"
          f"（已去掉通道篮子和过气板）")
    print(f"其中门控打开(vote≥2) {(cur['vote']>=2).sum()} 个, "
          f"价格处于上升且近5日至少3天打开 {len(rise)} 个")
    print()
    show = ["name", "vote", "g_turn", "g_amt", "g_price", "hot_days",
            "turnover_pct", "amount_yi", "z_turn", "z_amt", "z_price",
            "n_used", "concept_size"]
    print("近期热门且价格处于上升的概念:")
    if rise.empty:
        print("  无")
    else:
        print(rise[show].head(20).to_string(
            index=False, float_format=lambda v: f"{v:.2f}"))
    print()
    print("列: vote=三票之和(≥2打开)  g_turn/g_amt/g_price=换手加速度/成交额加速度/价格趋势")
    print("    turnover_pct=当日换手率%  amount_yi=当日成交额(亿元)")
    print("    z_*=对应票的z值  n_used=当日有行情的全A成分数 / concept_size=概念全成分")


if __name__ == "__main__":
    sys.exit(main())
