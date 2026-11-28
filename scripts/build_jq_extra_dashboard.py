#!/usr/bin/env python3
"""生成「市场雷达」HTML 报表 → data/jq_extra/jq_extra_dashboard.html

展示 data/jq_extra/ 下 9 组 JQData 扩展数据集（与 viz「市场雷达」tab 内嵌页面同源）:
  ① 龙虎榜        market_billboard_daily_agg.csv   营业部资金博弈
  ② 两融总括      market_mt_total_daily.csv         杠杆资金温度计
  ③ AH 溢价       market_ah_price_daily.csv         A/H 折溢价全景
  ④ 交易所概况    market_exchange_trade_daily.csv   沪深两市成交/PB/换手
  ⑤ 北向十大      market_hk_top10_active.csv        外资动向明细
  ⑥ 互联互通额度  market_ml_quota_daily.csv         北向/南向资金流量
  ⑦ 结算汇率      market_link_rate_daily.csv        港股通汇兑成本
  ⑧ 标的变动      market_el_const_change.csv        可交易池扩容/缩容
  ⑨ 概念板块      ths_concept/concept_list.csv + concept_members_latest.csv (同花顺)
  ⑩ 概念板块(聚宽) concept_list.csv + concept_members_latest.csv (旧聚宽 SC 码存档)

运行: python scripts/build_jq_extra_dashboard.py   (或被 viz /jq_extra 页面按需触发)
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA = os.path.join(BASE, "data", "jq_extra")
OUT = os.path.join(EXTRA, "jq_extra_dashboard.html")

CHART_START = "2016-01-01"  # 图表默认展示近 ~10 年


def f_csv(name: str) -> str:
    return os.path.join(EXTRA, name)


def read_csv(name: str, **kw) -> pd.DataFrame:
    p = f_csv(name)
    if not os.path.exists(p):
        return pd.DataFrame()
    return pd.read_csv(p, encoding="utf-8-sig", low_memory=False, **kw)


def xy(s: pd.Series, start: str = CHART_START, nd: int = 2, thin: tuple | None = None) -> list:
    """Series(date-indexed) → [[date, v], ...] 供 echarts time 轴。
    thin=(日期, n): 该日期之前每 n 天取 1 个点, 压缩远期历史体积。"""
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index)
    s = s[s.index >= pd.Timestamp(start)]
    if thin:
        t0, n = thin
        early = s[s.index < pd.Timestamp(t0)].iloc[::max(1, n)]
        late = s[s.index >= pd.Timestamp(t0)]
        s = pd.concat([early, late])
    return [[d.strftime("%Y-%m-%d"), round(float(v), nd)] for d, v in s.items()]


def sum_by_day(df: pd.DataFrame, col: str, date_col: str = "day") -> pd.Series:
    return df.groupby(date_col)[col].sum()


# ---------------------------------------------------------------- ① 龙虎榜
def build_billboard(name_map: dict) -> dict:
    bb = read_csv("market_billboard_daily_agg.csv",
                  usecols=["day", "code", "records", "net_value", "buy_value", "sell_value"])
    if bb.empty:
        return {"ok": False}
    for c in ["net_value", "buy_value", "sell_value"]:
        bb[c] = pd.to_numeric(bb[c], errors="coerce")
    bb["day"] = bb["day"].astype(str)
    g = bb.groupby("day")
    daily = pd.DataFrame({
        "net": g["net_value"].sum() / 1e8,      # 亿元
        "buy": g["buy_value"].sum() / 1e8,
        "sell": g["sell_value"].sum() / 1e8,
        "stocks": g["code"].nunique(),
    })
    thin = ("2023-01-01", 4)

    # 近 20 个上榜日的个股龙虎榜统计
    days20 = sorted(daily.index)[-20:]
    sub = bb[bb["day"].isin(days20)]
    st = sub.groupby("code").agg(
        cnt=("day", "count"),
        net_sum=("net_value", lambda s: s.sum() / 1e8),
        buy_sum=("buy_value", lambda s: s.sum() / 1e8),
    ).sort_values("net_sum", ascending=False)
    st = st[st["net_sum"].abs() >= 1e-4]  # 过滤全 0
    def _nm(c):
        """名称映射失败时退回常规后缀代码(001232.SZ), 不暴露 .XSHE。"""
        return name_map.get(c, name_map.get(_loc(c), _loc(c)))
    st["name"] = [_nm(c) for c in st.index]
    top_buy = st.head(15)
    top_sell = st.sort_values("net_sum").head(15)

    latest = daily.index.max()
    last_rows = bb[bb["day"] == latest]
    last_rows = last_rows.assign(
        net=last_rows["net_value"] / 1e8,
        buy=last_rows["buy_value"] / 1e8,
    ).sort_values("buy", ascending=False).head(15)
    last_rows["name"] = [_nm(c) for c in last_rows["code"]]

    return {
        "ok": True,
        "net": xy(daily["net"], thin=thin),
        "buy": xy(daily["buy"], thin=thin),
        "sell": xy(daily["sell"], thin=thin),
        "stocks": xy(daily["stocks"], nd=0, thin=thin),
        "last_day": latest,
        "last_buy": [[r["name"], round(r["buy"], 2), round(r["net"], 2), r["code"]] for r in last_rows.to_dict("records")],
        "top_buy": [[r["name"], round(r["net_sum"], 2), int(r["cnt"])] for r in top_buy.to_dict("records")],
        "top_sell": [[r["name"], round(r["net_sum"], 2), int(r["cnt"])] for r in top_sell.to_dict("records")],
    }


def _loc(code: str) -> str:
    """jq 代码 → 常规后缀 (000048.XSHE → 000048.SZ)。"""
    return str(code).replace(".XSHE", ".SZ").replace(".XSHG", ".SH")


# ---------------------------------------------------------------- ② 两融总括
def build_mt_total() -> dict:
    mt = read_csv("market_mt_total_daily.csv")
    if mt.empty:
        return {"ok": False}
    mt["date"] = mt["date"].astype(str)
    for c in ["fin_value", "fin_buy_value", "sec_value", "fin_sec_value"]:
        mt[c] = pd.to_numeric(mt[c], errors="coerce")
    # 两融余额由沪深交易所分别披露; 某一边缺失(披露延迟)会导致合计「假暴跌」。
    # 处理: 只保留沪深齐备的日子; 缺失日合计置 NaN(图上断点), 等次日补齐后自动恢复。
    n_ex = mt.groupby("date")["exchange_code"].nunique()
    full_days = n_ex[n_ex >= 2].index
    mt = mt[mt["date"].isin(full_days)]
    g = mt.groupby("date").sum(numeric_only=True)
    bal = g["fin_value"] / 1e8                # 融资余额, 亿
    buy = g["fin_buy_value"] / 1e8
    net_buy = buy - buy.shift(1)              # 融资净买入(近似, 偿还不可得)
    sec_bal = g["sec_value"] / 1e8
    thin = ("2023-01-01", 4)
    return {
        "ok": True,
        "bal": xy(bal, thin=thin),
        "net_buy": xy(net_buy, thin=thin),
        "sec_bal": xy(sec_bal, thin=thin),
        "buy": xy(buy, thin=thin),
        "last": _last_mt(g),
        "pending": sorted(set(n_ex.index) - set(full_days)),  # 已抓到但披露不齐的日期
    }


def _last_mt(g: pd.DataFrame) -> dict:
    d = g.index.max()
    r = g.loc[d]
    prev = g.index[-2] if len(g) >= 2 else None
    pb = g.loc[prev] if prev is not None else r * np.nan
    return {
        "date": d,
        "bal": round(r["fin_value"] / 1e8, 0),
        "bal_chg": round((r["fin_value"] - pb["fin_value"]) / 1e8, 0) if prev is not None else None,
        "buy": round(r["fin_buy_value"] / 1e8, 0),
        "net_buy": round((r["fin_buy_value"] - pb["fin_buy_value"]) / 1e8, 0) if prev is not None else None,
        "sec_bal": round(r["sec_value"] / 1e8, 1),
    }


# ---------------------------------------------------------------- ③ AH 溢价
def build_ah() -> dict:
    ah = read_csv("market_ah_price_daily.csv",
                  usecols=["day", "name", "a_code", "h_code", "a_price", "h_price", "h_a_comp"])
    if ah.empty:
        return {"ok": False}
    ah["day"] = ah["day"].astype(str)
    # h_a_comp = A价/H价×汇率修正(≈HKD→CNY), 即「A 溢价倍数」; >1 表示 A 贵
    g = ah.groupby("day")["h_a_comp"]
    med = g.median()
    premium = (med - 1) * 100  # % 溢价
    premium = premium[(premium.index >= "2014-11-17")]  # 沪港通开闸
    latest = ah["day"].max()
    d = ah[ah["day"] == latest].copy()
    d = d.sort_values("h_a_comp")
    low = d.head(12)   # A 折价/最小溢价
    high = d.tail(12)  # A 溢价最深
    thin = ("2022-01-01", 4)
    return {
        "ok": True,
        "premium": xy(premium, start="2014-11-17", thin=thin),
        "count": xy(g.count(), start="2014-11-17", nd=0, thin=thin),
        "last_day": latest,
        "low": [[r["name"], round(r["h_a_comp"], 3)] for r in low.to_dict("records")],
        "high": [[r["name"], round(r["h_a_comp"], 3)] for r in high.to_dict("records")],
        "median": round(float(med.loc[latest]), 3) if latest in med.index else None,
    }


# ---------------------------------------------------------------- ④ 交易所概况
def build_exchange(name_map: dict) -> dict:
    et = read_csv("market_exchange_trade_daily.csv")
    if et.empty:
        return {"ok": False}
    et["date"] = et["date"].astype(str)
    for c in ["money", "pe_average", "turnover_ratio", "total_market_cap"]:
        et[c] = pd.to_numeric(et[c], errors="coerce")
    keep = ["上海市场", "深圳市场"]
    et = et[et["exchange_name"].isin(keep) | et["exchange_name"].isin(["上海A股", "创业板", "深市主板", "中小企业板"])]
    mkt = {}
    thin = ("2023-01-01", 4)
    for nm in keep:
        s = et[et["exchange_name"] == nm].set_index("date").sort_index()
        mkt[nm] = {
            "money": xy(s["money"], thin=thin), "pe": xy(s["pe_average"], thin=thin),
            "turnover": xy(s["turnover_ratio"], thin=thin),
            "cap": xy(s["total_market_cap"], nd=0, thin=thin),
        }
    latest = et["date"].max()
    d = et[et["date"] == latest].sort_values("money", ascending=False)
    rows = [[r["exchange_name"], round(r["money"], 0), round(r["pe_average"], 2),
             round(r["turnover_ratio"], 2), r["date"]] for r in d.to_dict("records")]
    # 主板快照(上证/深证两个市场口径)
    snap = et[et["date"] == latest]
    sh = snap[snap["exchange_name"] == "上海市场"]
    sz = snap[snap["exchange_name"] == "深圳市场"]
    return {
        "ok": True, "last_day": latest, "markets": mkt, "rows": rows,
        "sh": _snap(sh), "sz": _snap(sz),
    }


def _snap(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    r = df.iloc[0]
    return {"money": round(r["money"], 0), "pe": round(r["pe_average"], 2),
            "turnover": round(r["turnover_ratio"], 2), "cap": round(r["total_market_cap"], 0)}


# ---------------------------------------------------------------- ⑤ 北向十大
def build_top10() -> dict:
    t = read_csv("market_hk_top10_active.csv", usecols=["day", "link_name", "rank", "code", "name", "buy", "sell", "total"])
    if t.empty:
        return {"ok": False}
    t["day"] = t["day"].astype(str)
    for c in ["buy", "sell", "total"]:
        t[c] = pd.to_numeric(t[c], errors="coerce") / 1e8
    latest = t["day"].max()
    d = t[t["day"] == latest]
    out = {}
    for link in ["沪股通", "深股通", "港股通(沪)", "港股通(深)"]:
        s = d[d["link_name"] == link].sort_values("rank")
        out[link] = [[r["code"], r["name"], round(r["total"], 2),
                      round(r["buy"], 2) if pd.notna(r["buy"]) else None,
                      round(r["sell"], 2) if pd.notna(r["sell"]) else None]
                     for r in s.to_dict("records")]
    return {"ok": True, "last_day": latest, "lists": out}


# ---------------------------------------------------------------- ⑥ 额度
def build_quota() -> dict:
    q = read_csv("market_ml_quota_daily.csv", usecols=["day", "link_name", "buy_amount", "sell_amount", "quota_daily_balance"])
    if q.empty:
        return {"ok": False}
    q["day"] = q["day"].astype(str)
    for c in ["buy_amount", "sell_amount", "quota_daily_balance"]:
        q[c] = pd.to_numeric(q[c], errors="coerce")
    north = q[q["link_name"].isin(["沪股通", "深股通"])].groupby("day")[["buy_amount", "sell_amount"]].sum()
    south = q[q["link_name"].isin(["港股通(沪)", "港股通(深)"])].groupby("day")[["buy_amount", "sell_amount"]].sum()
    thin = ("2023-01-01", 4)
    return {
        "ok": True,
        "n_buy": xy(north["buy_amount"], thin=thin), "n_sell": xy(north["sell_amount"], thin=thin),
        "s_buy": xy(south["buy_amount"], thin=thin), "s_sell": xy(south["sell_amount"], thin=thin),
        "net_north": xy(north["buy_amount"] - north["sell_amount"], thin=thin),
        "net_south": xy(south["buy_amount"] - south["sell_amount"], thin=thin),
        "note": "2024-08-16 起北向买卖总额不再逐日披露，曲线仅到该日；此后见「北向十大」页签。",
    }


# ---------------------------------------------------------------- ⑦ 结算汇率
def build_link_rate() -> dict:
    lr = read_csv("market_link_rate_daily.csv",
                  usecols=["day", "link_name", "refer_bid_rate", "refer_ask_rate", "settle_bid_rate", "settle_ask_rate"])
    if lr.empty:
        return {"ok": False}
    lr["day"] = lr["day"].astype(str)
    for c in ["refer_bid_rate", "refer_ask_rate", "settle_bid_rate", "settle_ask_rate"]:
        lr[c] = pd.to_numeric(lr[c], errors="coerce")
    out = {}
    thin = ("2023-01-01", 4)
    for link in ["港股通(沪)", "港股通(深)"]:
        s = lr[lr["link_name"] == link].set_index("day").sort_index()
        mid_ref = (s["refer_bid_rate"] + s["refer_ask_rate"]) / 2
        mid_set = (s["settle_bid_rate"] + s["settle_ask_rate"]) / 2
        out[link] = {"ref": xy(mid_ref, nd=5, thin=thin), "settle": xy(mid_set, nd=5, thin=thin),
                     "spread_pct": xy((mid_set / mid_ref - 1) * 100, nd=3, thin=thin)}
    return {"ok": True, "links": out}


# ---------------------------------------------------------------- ⑧ 标的变动
def build_const_change() -> dict:
    cc = read_csv("market_el_const_change.csv", usecols=["link_name", "code", "change_date", "direction"])
    if cc.empty:
        return {"ok": False}
    cc["change_date"] = cc["change_date"].astype(str)
    ym = cc["change_date"].str[:7]
    piv = cc.groupby([ym, "direction"]).size().unstack(fill_value=0)
    for c in ["IN", "OUT"]:
        if c not in piv.columns:
            piv[c] = 0
    g = cc.groupby(["change_date", "link_name", "direction"]).size().reset_index(name="n")
    # 半年度调整生效日事件表
    adj = g[g["n"] > 100].sort_values("change_date")  # 大调整(定期纳入/剔除)
    return {
        "ok": True,
        "months": piv.index.tolist(),
        "in": piv["IN"].tolist(), "out": piv["OUT"].tolist(),
        "big": [[r["change_date"], r["link_name"], r["direction"], int(r["n"])] for r in adj.to_dict("records")][-40:],
        "total_in": int((cc["direction"] == "IN").sum()),
        "total_out": int((cc["direction"] == "OUT").sum()),
    }


# ---------------------------------------------------------------- ⑨ 概念板块
# 概念清洗规则 (2026-11): 排行榜剔除「一次性事件炒作已平息 / 业绩预告期次板 / 成分过少噪音板」。
# 产品/技术/政策类主题 (如 元宇宙、雄安新区、自贸区) 即使遇冷也保留 —— 只剔除明确过气的事件板。
MIN_CONCEPT_MEMBERS = 10  # 成分数下限: 低于此数的板块等权涨跌幅噪音过大
STALE_CONCEPTS = {
    # 公共卫生事件炒作(已平息)
    "禽流感", "超级真菌", "口罩", "新冠检测", "猴痘", "肝炎概念", "方舱医院", "血氧仪",
    "抗病毒面料", "熊去氧胆酸", "核污染防治", "流感", "青蒿素",
    # 地缘冲突(2022 俄乌)
    "俄乌冲突概念", "中俄贸易",
    # 体育赛事(已闭幕)
    "杭州亚运会", "世界杯",
    # 一次性公司/项目事件(已兑现)
    "迪士尼", "可燃冰",
}
# 业绩预告期次板 (三季报预增/24中报预增/26中报预增...): 每个报告期重复建板, 不属于主题概念
STALE_NAME_PATTERN = "预增"

def build_concept(name_map: dict | None = None) -> dict:
    """概念板块（同花顺 iFinD 数据源, scripts/ingest_ths_concept.py 适配产物）。

    热力图/排行口径: ths_concept_daily 官方概念指数 ret_concept × 100（免现算、含北交所,
    与同花顺软件口径一致）; 成分股明细(下钻)用最新周快照, 个股今日/5日涨跌复用
    market_concept_stock_daily.csv(聚宽全A收盘)。旧聚宽概念文件仅剩 vote2/top3 量化链路使用。
    """
    name_map = name_map or {}
    ths = os.path.join(BASE, "data", "ths_concept")
    lst_p = os.path.join(ths, "concept_list.csv")
    mem_p = os.path.join(ths, "concept_members_latest.csv")
    if not (os.path.exists(lst_p) and os.path.exists(mem_p)):
        return {"ok": False, "err": "先跑 python3 scripts/ingest_ths_concept.py 消化同花顺导出"}
    lst = pd.read_csv(lst_p, encoding="utf-8-sig", dtype=str)
    mem = pd.read_csv(mem_p, encoding="utf-8-sig", dtype=str)
    if lst.empty or mem.empty:
        return {"ok": False}
    lst = lst.set_index("concept_code")
    cnt = mem.groupby("concept_code").size()
    lst["members"] = cnt
    n_zero = int(lst["members"].isna().sum())      # 成分=0 的空板块(退市/概念下架)
    lst = lst.dropna(subset=["members"]).copy()
    lst["members"] = lst["members"].astype(int)

    # ---- 清洗: 过气事件 / 业绩预告期次 / 成分<10 噪音 ----
    nm = lst["name"].astype(str)
    m_event = nm.isin(STALE_CONCEPTS)
    m_earn = nm.str.contains(STALE_NAME_PATTERN, regex=False)
    m_tiny = lst["members"] < MIN_CONCEPT_MEMBERS
    drop_mask = m_event | m_earn | m_tiny
    reason = np.where(m_event, "过气事件", np.where(m_earn, "业绩预告期次", "成分<10"))
    dropped = pd.DataFrame({
        "name": lst.loc[drop_mask, "name"],
        "start": lst.loc[drop_mask, "start_date"].astype(str).str[:10],
        "members": lst.loc[drop_mask, "members"],
        "reason": reason[drop_mask],
    }).sort_values("members", ascending=False)
    lst = lst[~drop_mask]
    mem = mem[mem["concept_code"].isin(lst.index)]  # 曲线/成分明细同步瘦身
    cnt = cnt.reindex(lst.index).dropna().astype(int)

    out = {
        "ok": True,
        "n_concepts": int(lst.shape[0]),
        "n_filtered": int(len(dropped)),
        "n_zero": n_zero,
        "filtered": [[r["name"], r["start"], int(r["members"]), r["reason"]]
                     for _, r in dropped.iterrows()],
        "snapshot_age_days": int((pd.Timestamp.now() - pd.Timestamp(os.path.getmtime(mem_p), unit="s")).days),
        "top": [[i, r["name"], int(r["members"]), str(r["start_date"])[:10]]
                for i, r in lst.sort_values("members", ascending=False).head(30).iterrows()],
        "dist": [[str(n), int((cnt == n).sum())] for n in sorted(cnt.unique()) if n <= 300][:40],
    }

    # ---- 同花顺概念指数日行情 → 热力图/排行口径 (官方 ret_concept × 100) ----
    daily_p = os.path.join(BASE, "data", "ths_concept", "ths_concept_daily.csv")
    if not os.path.exists(daily_p):
        out["perf_ok"] = False
        out["err"] = "缺 data/ths_concept/ths_concept_daily.csv, 重跑 ingest_ths_concept.py"
        return out
    idx = pd.read_csv(daily_p, engine="pyarrow",
                      usecols=["time", "concept_code", "ret_concept"])
    idx = idx[idx["concept_code"].isin(lst.index)].copy()
    idx["date"] = pd.to_datetime(idx["time"].astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d")
    idx["r"] = pd.to_numeric(idx["ret_concept"], errors="coerce") * 100.0
    idx = idx.dropna(subset=["r"])
    if idx.empty:
        out["perf_ok"] = False
        return out
    dates = sorted(idx["date"].unique())
    last_day = dates[-1]
    set5, set20 = set(dates[-5:]), set(dates[-20:])

    # ---- r1/r5/r20 (概念指数涨幅直接求和) + 涨/跌概念统计 ----
    r1 = idx[idx["date"] == last_day].set_index("concept_code")["r"]
    r5 = idx[idx["date"].isin(set5)].groupby("concept_code")["r"].sum()
    r20 = idx[idx["date"].isin(set20)].groupby("concept_code")["r"].sum()
    up_ratio = round(float((r1 > 0).mean() * 100), 1)
    for cname, s in [("r1", r1), ("r5", r5), ("r20", r20)]:
        lst[cname] = s

    # ---- 每概念日涨跌幅曲线 (供热力图) ----
    # 曲线只截近 CURVE_DAYS 个交易日: 热力图窗口最长 60 日, 全量 5 年会让内嵌 JSON 膨胀到 ~5MB
    full_dates = dates
    CURVE_DAYS = 250
    dates = dates[-CURVE_DAYS:]
    piv = idx.pivot_table(index="concept_code", columns="date", values="r",
                          aggfunc="last").reindex(columns=dates)
    curve = {c: [None if pd.isna(v) else round(float(v), 2) for v in row] for c, row in piv.iterrows()}
    trend_s = idx.groupby("date")["r"].mean()
    trend_s = trend_s[trend_s.index >= dates[0]]

    # ---- 个股级明细 (下钻弹窗): 最新周快照成分 × 聚宽全A行情(北交所无行情沉底) ----
    px = read_csv("market_concept_stock_daily.csv", usecols=["date", "jq_code", "close", "paused"])
    if px.empty:
        out["perf_ok"] = False
        return out
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    px["paused"] = pd.to_numeric(px["paused"], errors="coerce").fillna(0).astype(int)
    px = px[(px["paused"] == 0) & px["close"].notna()].copy()
    px["pct"] = px.groupby("jq_code")["close"].pct_change() * 100  # 组内首日为 NaN
    px_dates = sorted(px["date"].unique())
    px_last = px_dates[-1]                      # 个股行情与概念指数的最新日可能差 1~2 天
    set5, set20 = set(px_dates[-5:]), set(px_dates[-20:])

    # ---- 成分股明细 (下钻弹窗) + 当日涨/跌家数 (个股口径, 北交所无行情自动沉底) ----
    s1 = px[px["date"] == px_last].set_index("jq_code")["pct"]
    s5 = px[px["date"].isin(set5)].groupby("jq_code")["pct"].agg(p5="sum", up5=lambda s: int((s > 0).sum()), n5="count")
    stock_names: dict[str, str] = {}   # 全局名称字典, members 只存代码省体积
    members: dict[str, list] = {}
    for code, grp in mem.groupby("concept_code"):
        rows = []
        for jq in grp["jq_code"].astype(str):
            disp = _loc(jq)
            if disp not in stock_names:
                stock_names[disp] = name_map.get(jq, name_map.get(disp, disp))
            p1 = s1.get(jq, np.nan)
            if jq in s5.index:
                rr = s5.loc[jq]
                p5, up5 = round(float(rr["p5"]), 2), f"{int(rr['up5'])}/{int(rr['n5'])}"
            else:
                p5, up5 = None, "—"
            rows.append([disp,
                         None if pd.isna(p1) else round(float(p1), 2), p5, up5])
        members[code] = rows
    mlast = mem[mem["jq_code"].isin(s1.index)]
    up_n = mlast.assign(_u=(mlast["jq_code"].map(s1) > 0).astype(int)).groupby("concept_code")["_u"].sum()
    dn_n = mlast.assign(_d=(mlast["jq_code"].map(s1) < 0).astype(int)).groupby("concept_code")["_d"].sum()
    for cname, s in [("up", up_n), ("dn", dn_n)]:
        lst[cname] = s

    # r1/dates 来自概念指数; up/dn 为个股口径(成分有行情的涨跌家数); scored 若有空值剔除
    scored = lst.dropna(subset=["r1"])

    def _rank(df: pd.DataFrame) -> list:
        # [code,name,start,r1,r5,r20,成员,涨家,跌家] — 默认按成立日期倒序(最新概念在前)
        df = df.copy()
        df["_sd"] = pd.to_datetime(df["start_date"], errors="coerce")
        df = df.sort_values(["_sd", "code" if "code" in df.columns else df.index.name],
                            ascending=[False, True], kind="stable")
        return [[i, r["name"], str(r["start_date"])[:10],
                 None if pd.isna(r["r1"]) else round(float(r["r1"]), 2),
                 None if pd.isna(r["r5"]) else round(float(r["r5"]), 2),
                 None if pd.isna(r["r20"]) else round(float(r["r20"]), 2),
                 int(r["members"]), int(r["up"]) if "up" in r and pd.notna(r["up"]) else 0,
                 int(r["dn"]) if "dn" in r and pd.notna(r["dn"]) else 0]
                for i, r in df.iterrows()]

    out.update({
        "perf_ok": True,
        "perf_day": last_day,                        # 概念指数最新日 (官方 ret_concept)
        "perf_start": full_dates[0],                 # 指数覆盖起点 (曲线仅含近 CURVE_DAYS 日)
        "perf_days": len(full_dates),
        "up_ratio": up_ratio,                        # 上涨概念占比 (概念指数口径)
        "board": _rank(scored),                      # 概念排名 [code,name,start,r1,r5,r20,成员,涨家,跌家] 按成立日倒序
        "stock_names": stock_names,                  # 全局名称字典 {显示代码: 名称}, members 复用
        "dates": [str(d) for d in dates],            # 曲线共用横轴
        "curve": curve,                              # 每概念日涨跌幅(%) — 同花顺官方概念指数
        "members": members,                          # 每概念成分股 [[代码,今日%,5日%,5日上涨]...]
        "trend": xy(trend_s, dates[0]),              # 全市场概念均值温度计
    })
    return out


def build_concept_jq() -> dict:
    """旧聚宽概念热力图（SC 码等权口径存档版, 2026-11 起成分停抓）。

    复用停抓前的存量文件: concept_list.csv(401 板块) + concept_members_latest.csv
    + market_concept_stock_daily.csv(聚宽全A收盘, 与 SC 下钻共用)。等权日涨跌 =
    成分股 pct_change 均值 —— 与旧版热力图口径完全一致; 涨/跌家数与 r1/r5/r20 均
    等权口径。下钻弹窗仍走 /api/jq_extra/concept_members(THS 成分, 概念重叠时口径一致)。"""
    lst = read_csv("concept_list.csv", usecols=["concept_code", "name", "start_date"], dtype=str)
    mem_p = f_csv("concept_members_latest.csv")
    px_p = f_csv("market_concept_stock_daily.csv")
    if lst.empty or not (os.path.exists(mem_p) and os.path.exists(px_p)):
        return {"ok": False, "perf_ok": False}
    lst = lst.set_index("concept_code")

    # 成分沿用停抓前快照(旧口径 401 板块 vs THS 现行 388, 仅叠加层展示不参与下钻口径)
    mem = pd.read_csv(mem_p, encoding="utf-8-sig", usecols=["concept_code", "jq_code"], dtype=str)
    mem = mem[mem["concept_code"].isin(lst.index)].copy()
    cnt = mem.groupby("concept_code").size()
    lst["members"] = cnt
    # 与现行清洗规则对齐(成分<10 的噪音板 + 过气事件板), 保持两张热力图行集合可比
    nm = lst["name"].astype(str)
    drop_mask = nm.isin(STALE_CONCEPTS) | nm.str.contains(STALE_NAME_PATTERN, regex=False) \
        | (lst["members"] < MIN_CONCEPT_MEMBERS)
    lst = lst[~drop_mask]
    mem = mem[mem["concept_code"].isin(lst.index)]
    if lst.empty:
        return {"ok": True, "perf_ok": False}

    # 全A 收盘 → 逐股日涨跌幅 (paused 剔除, 组内首日 NaN)
    px = pd.read_csv(px_p, engine="pyarrow",
                     usecols=["date", "jq_code", "close", "paused"],
                     dtype={"date": "string", "jq_code": "string"})
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    px["paused"] = pd.to_numeric(px["paused"], errors="coerce").fillna(0).astype(int)
    px = px[(px["paused"] == 0) & px["close"].notna()]
    px["r"] = px.groupby("jq_code")["close"].pct_change() * 100.0
    px = px.dropna(subset=["r"])

    dates = sorted(px["date"].unique())
    last_day = dates[-1]
    # ---- 等权矩阵: R[股票, 日期] = 日涨跌幅% → 每概念逐日 nanmean (直接 merge 会膨胀到 ~34M 行) ----
    codes = {c: i for i, c in enumerate(px["jq_code"].unique())}
    R = np.full((len(codes), len(dates)), np.nan)
    R[px["jq_code"].map(codes).to_numpy(),
      pd.Index(dates).get_indexer(px["date"])] = px["r"].to_numpy()

    concepts = list(lst.index)
    mem_groups = mem.groupby("concept_code")["jq_code"].apply(
        lambda s: [codes[c] for c in s if c in codes])
    mean_mat = np.full((len(concepts), len(dates)), np.nan)
    up_n = pd.Series(0, index=concepts, dtype=int)
    dn_n = pd.Series(0, index=concepts, dtype=int)
    s_last = R[:, -1]   # 最新日逐股涨跌 (涨/跌家数用)
    for k, code in enumerate(concepts):
        idxs = mem_groups.get(code, [])
        if idxs:
            sub = R[idxs]
            n = (~np.isnan(sub)).sum(axis=0)
            mean_mat[k] = np.where(n > 0, np.nansum(sub, axis=0) / np.maximum(n, 1), np.nan)
        sl = s_last[idxs]
        sl = sl[~np.isnan(sl)]
        up_n[code] = int((sl > 0).sum())
        dn_n[code] = int((sl < 0).sum())

    # 等权口径 r1/r5/r20 (对每日等权均值直接可加, 与旧版热力图一致)
    r1 = pd.Series(mean_mat[:, -1], index=concepts)
    r5 = pd.Series(np.nansum(mean_mat[:, -5:], axis=1), index=concepts)
    r20 = pd.Series(np.nansum(mean_mat[:, -20:], axis=1), index=concepts)
    up_ratio = round(float((r1.dropna() > 0).mean() * 100), 1)
    for cname, s in [("r1", r1), ("r5", r5), ("r20", r20)]:
        lst[cname] = s
    for cname, s in [("up", up_n), ("dn", dn_n)]:
        lst[cname] = s

    scored = lst.dropna(subset=["r1"])
    if scored.empty:
        return {"ok": True, "perf_ok": False}
    # board 行结构与 THS 版一致 → 前端同一渲染函数复用
    sd = pd.to_datetime(scored["start_date"], errors="coerce")
    scored = scored.assign(_sd=sd).sort_values(["_sd", scored.index.name or "concept_code"],
                                               ascending=[False, True], kind="stable")
    board = [[i, r["name"], str(r["start_date"])[:10],
              None if pd.isna(r["r1"]) else round(float(r["r1"]), 2),
              None if pd.isna(r["r5"]) else round(float(r["r5"]), 2),
              None if pd.isna(r["r20"]) else round(float(r["r20"]), 2),
              int(r["members"]),
              int(r["up"]) if "up" in r and pd.notna(r["up"]) else 0,
              int(r["dn"]) if "dn" in r and pd.notna(r["dn"]) else 0]
             for i, r in scored.iterrows()]

    # 曲线只截近 250 个交易日 (与 THS 版一致, 热力图窗口最长 60 日); 只存 board 内概念省体积
    full_dates = dates
    CURVE_DAYS = 250
    dates = dates[-CURVE_DAYS:]
    keep = set(scored.index)
    curve = {}
    for k, code in enumerate(concepts):
        if code not in keep:
            continue
        curve[code] = [None if np.isnan(v) else round(float(v), 2)
                       for v in mean_mat[k, -CURVE_DAYS:]]

    return {
        "ok": True,
        "perf_ok": True,
        "perf_day": last_day,
        "perf_start": full_dates[0],
        "perf_days": len(full_dates),
        "n_concepts": int(scored.shape[0]),
        "up_ratio": up_ratio,
        "board": board,
        "dates": [str(d) for d in dates],
        "curve": curve,
    }


# ---------------------------------------------------------------- ⑨b 概念门控(vote2)
GATE_WARM = "2024-10-01"    # 价格暖机起点(为 2025-01-02 的 MA60 凑足 60 日窗口)
GATE_VSTART = "2025-01-01"  # 三票/门控展示起点


def build_concept_gate(parquet: str = "concept_vote2_daily.parquet",
                       thr_csv: str = "concept_gate_thresholds.csv") -> dict:
    """概念三票门控数据(压缩内嵌前端)。SC 码版与 THS 版共用本函数:

    - SC 版: data/jq_extra/concept_vote2_daily.parquet (默认参数, 聚宽概念码)
    - THS 版: data/ths_concept/concept_vote2_daily_ths.parquet (885xxx.TI, 票C=官方指数)

    rank 直接进 D JSON 供排行表; 序列体积大, 单独 zlib+base64 走 __GATE_B64__ 标记:
      {"d":[日期...], "vs":展示起点下标, "c":[{n,v0,g,zt,za,zp,tu,am,p,v,fg,a,b,c}]}
      p=等权指数×10(全长, 含暖机段)  v=投票(≥vs)  fg=三票开关位掩码A4/B2/C1(≥vs)  a/b/c=票A/B/C z×100(≥vs)
      g=[票A,票B,票C] 最新开关  tu=换手率%×10  am=成交额亿×10
    """
    import base64
    import zlib

    # 相对路径按项目根(BASE)解析; "xxx.parquet" 裸文件名则按其所在目录(兼容 SC 版旧调用)
    path = parquet if os.path.isabs(parquet) else (
        os.path.join(BASE, parquet) if "/" in parquet else os.path.join(EXTRA, parquet))
    if not os.path.exists(path):
        return {"ok": False}
    thr_p = thr_csv if os.path.isabs(thr_csv) else os.path.join(os.path.dirname(path), thr_csv)
    thr_map = {}
    if os.path.exists(thr_p):
        t = pd.read_csv(thr_p, encoding="utf-8-sig")
        thr_map = {r["concept_code"]: (float(r["thr_turn"]), float(r["thr_amt"]), float(r["thr_price"]))
                   for _, r in t.iterrows()}
    o = pd.read_parquet(path)
    o["date"] = pd.to_datetime(o["date"])
    last_day = o["date"].max()
    last = o[o["date"] == last_day]
    lb = last[(last["is_basket"] == 0) & (last["is_stale"] == 0)].copy()
    lb["zsum"] = lb[["z_turn", "z_amt", "z_price"]].sum(axis=1, min_count=1)
    lb = lb.sort_values(["vote", "zsum"], ascending=[False, False], na_position="last")
    names = lb["name"].tolist()

    view = o[(o["date"] >= GATE_WARM) & (o["name"].isin(names))]
    dates = sorted(view["date"].unique())
    dstr = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    vs = next((i for i, s in enumerate(dstr) if s >= GATE_VSTART), 0)

    piv = view.pivot(index="date", columns="name", values="price_idx").reindex(pd.DatetimeIndex(dates))
    gp = {c: view.pivot(index="date", columns="name", values=c).reindex(pd.DatetimeIndex(dates))
          for c in ("vote", "z_turn", "z_amt", "z_price", "g_turn", "g_amt", "g_price")}

    def enc(v, mult):
        return None if pd.isna(v) else int(round(float(v) * mult))

    cons, rank = [], []
    for nm in names:
        r = lb[lb["name"] == nm].iloc[0]
        zt, za, zp = enc(r["z_turn"], 100), enc(r["z_amt"], 100), enc(r["z_price"], 100)
        ta, tb, tc = thr_map.get(r["concept_code"], (0.3, 0.3, 0.5))
        cons.append({
            "n": nm, "v0": int(r["vote"]),
            "g": [int(r["g_turn"]), int(r["g_amt"]), int(r["g_price"])],
            "zt": zt, "za": za, "zp": zp,
            "tu": enc(r["turnover_pct"], 10), "am": enc(r["amount_yi"], 10),
            "th": [enc(ta, 100), enc(tb, 100), enc(tc, 100)],
            "p": [enc(v, 10) for v in piv[nm]],
            "v": [enc(gp["vote"][nm].iloc[i], 1) for i in range(vs, len(dates))],
            "fg": [int(bool(gp["g_turn"][nm].iloc[i])) * 4 + int(bool(gp["g_amt"][nm].iloc[i])) * 2
                   + int(bool(gp["g_price"][nm].iloc[i]))
                   for i in range(vs, len(dates))],
            "a": [enc(gp["z_turn"][nm].iloc[i], 100) for i in range(vs, len(dates))],
            "b": [enc(gp["z_amt"][nm].iloc[i], 100) for i in range(vs, len(dates))],
            "c": [enc(gp["z_price"][nm].iloc[i], 100) for i in range(vs, len(dates))],
        })
        rank.append([nm, int(r["vote"]), zt, za, zp,
                     enc(r["turnover_pct"], 10), enc(r["amount_yi"], 10),
                     enc(ta, 100), enc(tb, 100), enc(tc, 100)])
    payload = json.dumps({"d": dstr, "vs": vs, "c": cons}, separators=(",", ":"), ensure_ascii=False)
    b64 = base64.b64encode(zlib.compress(payload.encode("utf-8"), 9)).decode("ascii")
    return {
        "ok": True,
        "day": last_day.strftime("%Y-%m-%d"),
        "n": len(names),
        "n_open": int((lb["vote"] >= 2).sum()),
        "rank": rank,
        "b64": b64,
    }


# ---------------------------------------------------------------- main
def main() -> None:
    name_map = {}
    smb = os.path.join(BASE, "data", "stock_main_business.csv")
    if os.path.exists(smb):
        m = pd.read_csv(smb, usecols=["代码", "股票简称"], encoding="utf-8-sig").drop_duplicates("代码")
        name_map = dict(zip(m["代码"], m["股票简称"]))

    data = {
        "billboard": build_billboard(name_map),
        "mt": build_mt_total(),
        "ah": build_ah(),
        "exchange": build_exchange(name_map),
        "top10": build_top10(),
        "quota": build_quota(),
        "rate": build_link_rate(),
        "const": build_const_change(),
        "concept": build_concept(name_map),
        "concept_jq": build_concept_jq(),                                       # 聚宽等权热力图存档
        "concept_gate": build_concept_gate(),                                   # SC 码(聚宽)版
        "concept_gate_ths": build_concept_gate(                                 # 同花顺版(票C=官方指数)
            "data/ths_concept/concept_vote2_daily_ths.parquet",
            "concept_gate_thresholds_ths.csv"),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(HTML_TEMPLATE
                .replace("__DATA__", json.dumps(data, ensure_ascii=False))
                .replace("__GATE_B64__", data["concept_gate"].get("b64", ""))
                .replace("__GATE_B64_THS__", data["concept_gate_ths"].get("b64", "")))
    size = os.path.getsize(OUT) / 1024
    print(f"已生成 {OUT} ({size:.0f} KB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>市场雷达 · JQ 扩展数据</title>
<script src="/docs/assets/echarts.min.js"></script>
<script>
// iframe 内加载失败时回退 CDN
if (!window.echarts) document.write('<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"><\/script>');
</script>
<style>
:root{--bg:#0e1117;--card:#161b26;--bd:#232b3b;--tx:#dde3ee;--sub:#8b94a8;
      --bull:#e05d5d;--bear:#3ba776;--gold:#d9a441;--blue:#5b8def;--violet:#8f7fd6}
*{margin:0;padding:0;box-sizing:border-box}
html,body{scrollbar-width:none}   /* Firefox: 隐藏滚动条; 滚动发生在根元素, html/body 都要设 */
::-webkit-scrollbar{display:none;width:0;height:0}   /* Chrome/Safari: 隐藏根滚动条及所有内部滚动条(滚动功能保留) */
body{background:var(--bg);color:var(--tx);font:14px/1.5 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;padding:20px}
.wrap{max-width:1360px;margin:0 auto}
h1{font-size:20px;font-weight:600;margin-bottom:2px}
.sub{color:var(--sub);font-size:12px;margin-bottom:16px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px}
.tabs button{padding:6px 14px;border-radius:8px;border:1px solid var(--bd);background:var(--card);
  color:var(--sub);cursor:pointer;font:600 13px/1.4 inherit;transition:.15s}
.tabs button.on{background:var(--accent,#2563eb);border-color:var(--accent,#2563eb);color:#fff}
.tabs button:hover{color:var(--tx)}
.pane{display:none}.pane.on{display:block}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 14px;margin-bottom:12px}
.card h3{font-size:13px;font-weight:600;display:flex;align-items:center;gap:8px;margin-bottom:6px}
.card .tag{font-size:10px;padding:1px 7px;border-radius:9px;background:#1f2937;color:var(--sub);font-weight:400}
.note{color:var(--sub);font-size:11px;margin-top:4px;line-height:1.5}
.chart{width:100%;height:300px}
.chart.tall{height:420px}
.readings{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px}
.reading{flex:1;min-width:150px;background:#101623;border:1px solid var(--bd);border-radius:10px;padding:8px 12px}
.reading .k{font-size:11px;color:var(--sub)}
.reading .v{font-size:18px;font-weight:700;font-variant-numeric:tabular-nums}
.pos{color:var(--bull)}.neg{color:var(--bear)}.neu{color:var(--gold)}
table{width:100%;border-collapse:collapse;font-size:12px}
th{color:var(--sub);text-align:left;font-weight:500;padding:4px 6px;border-bottom:1px solid var(--bd);position:sticky;top:0;background:var(--card)}
td{padding:4px 6px;border-bottom:1px solid #1c2331}
td.num{font-variant-numeric:tabular-nums;text-align:right}
th.num{text-align:right}
.tbl-wrap{max-height:420px;overflow:auto;scrollbar-width:none}
.tbl-wrap::-webkit-scrollbar{width:0;height:0}
.up{color:var(--bull)}.dn{color:var(--bear)}
</style>
</head>
<body>
<div class="wrap">
  <h1>市场雷达 <span style="font-size:13px;color:var(--sub);font-weight:400">JQData 扩展数据集</span></h1>
  <div class="sub">龙虎榜 · 两融 · AH 溢价 · 交易所概况 · 北向十大 · 互联互通额度 · 结算汇率 · 标的变动 · 概念板块(同花顺) · 概念板块(聚宽)
   — 生成时间 <span id="genTime"></span> · 由 <code>scripts/build_jq_extra_dashboard.py</code> 从 <code>data/jq_extra/</code> 汇总</div>
  <div class="tabs" id="tabs"></div>
  <div id="panes"></div>
</div>
<script>
const D = __DATA__;
const CHARTS = [];
function mk(id, opt){ const el = document.getElementById(id); if(!el) return;
  const c = echarts.init(el, null, {renderer:"canvas"}); c.setOption(opt); CHARTS.push(c); }
window.addEventListener("resize", ()=>CHARTS.forEach(c=>c.resize()));

const BASE_OPT = {
  grid:{left:52,right:16,top:28,bottom:40},
  tooltip:{trigger:"axis",axisPointer:{type:"cross"}},
  xAxis:{type:"time",axisLine:{lineStyle:{color:"#2a3346"}},axisLabel:{color:"#8b94a8",fontSize:10}},
  yAxis:{type:"value",scale:true,splitLine:{lineStyle:{color:"#1c2331"}},axisLabel:{color:"#8b94a8",fontSize:10}},
};
const DEFAULT_WINDOW_DAYS = 30;  // 默认显示窗口: 最近1个月
function DZ(){ return [
  {type:"inside",filterMode:"none"},
  {type:"slider",height:14,bottom:6, labelFormatter:()=>"", borderColor:"#232b3b",
   backgroundColor:"#101623", fillerColor:"rgba(91,141,239,.15)",
   handleStyle:{color:"#5b8def",borderColor:"#5b8def"}, moveHandleStyle:{color:"#3a4560"},
   dataBackground:{lineStyle:{color:"#3a4560"},areaStyle:{color:"rgba(58,69,96,.3)"}},
   selectedDataBackground:{lineStyle:{color:"#5b8def"},areaStyle:{color:"rgba(91,141,239,.2)"}},
   textStyle:{color:"#8b94a8",fontSize:9}}]; }
function applyDefaultZoom(o){
  // 时间轴图: 默认窗口=最近1个月; 若数据整体早于窗口(如北向2024-08停更)则显示全部
  o.dataZoom = DZ();
  let minT = Infinity, maxT = -Infinity;
  for (const s of (o.series||[])) for (const d of (s.data||[])) {
    const t = Array.isArray(d) ? +new Date(d[0]) : NaN;
    if (!isNaN(t)) { if (t < minT) minT = t; if (t > maxT) maxT = t; }
  }
  if (isFinite(minT) && isFinite(maxT)) {
    const cut = Date.now() - DEFAULT_WINDOW_DAYS * 864e5;
    if (minT < cut && maxT >= cut) {
      o.dataZoom[0].startValue = cut; o.dataZoom[1].startValue = cut;
    }
  }
  return o;
}
// 类目轴(如月度)版: 默认窗口=最近 N 个类目(约1个月粒度的类目取最近1个跨度, 此处按日期推)
function applyCatZoom(o, cats, cut){
  o.dataZoom = DZ();
  const idx = cats.findIndex(c => c >= cut);
  if (idx > 0) { o.dataZoom[0].startValue = idx; o.dataZoom[1].startValue = idx; }
  return o;
}
function lineOpt(series, extra={}){
  const o = {...BASE_OPT, ...extra};
  o.series = series.map(s => ({type:"line", name:s.name, data:s.data, showSymbol:!s.data || s.data.length<40,
    lineStyle:{color:s.color||"#5b8def",width:1.5}, itemStyle:{color:s.color||"#5b8def"},
    areaStyle: s.area?{opacity:.12,color:s.color||"#5b8def"}:null, yAxisIndex: s.y2?1:0}));
  if(series.some(s=>s.y2)) o.yAxis=[BASE_OPT.yAxis,{type:"value",scale:true,splitLine:{show:false},axisLabel:{color:"#8b94a8",fontSize:10}}];
  if(series.length>1) o.legend={top:0,right:0,textStyle:{color:"#8b94a8",fontSize:10},itemWidth:14,itemHeight:8};
  return applyDefaultZoom(o);
}
function barOpt(cats, vals, color, name){
  return {...BASE_OPT, tooltip:{trigger:"axis"},
    xAxis:{...BASE_OPT.xAxis, type:"category", data:cats, axisLabel:{color:"#8b94a8",fontSize:10}},
    series:[{type:"bar", name:name||"", data:vals, itemStyle:{color:color}}]};
}
function delta(v, unit=""){
  if(v==null) return "—";
  const cls = v>0?"pos":v<0?"neg":"neu";
  const arrow = v>0?"▲":v<0?"▼":"■";
  return `<span class="${cls}">${arrow} ${v>0?"+":""}${v}${unit}</span>`;
}
const fmtY = v => v>=1e8 ? (v/1e8).toFixed(1)+"万亿" : v>=1e4 ? (v/1e4).toFixed(1)+"亿" : Math.round(v);
const nf = (v,d=2) => v==null ? "—" : Number(v).toLocaleString("zh-CN",{maximumFractionDigits:d, minimumFractionDigits:d});
// 通用表格: rows=[c1,c2,...], colorCol=按该列着色(可选), barCol=按该列画条形(可选)
// 对齐规则: 首列左对齐, 其余列右对齐, 表头与数据列对齐方式一致
function simpleTable(rows, headers, colorCol, barCol, barMax){
  const max = barMax || Math.max(...rows.map(r=>Math.abs(r[barCol])), 1);
  let h = "<table><tr>" + headers.map((x,i)=> i===0 ? "<th>"+x+"</th>" : "<th class='num'>"+x+"</th>").join("")
    + (barCol!=null?"<th style='width:30%'></th>":"") + "</tr>";
  for (const r of rows){
    h += "<tr>" + r.map((c,i)=>{
      const cls = (i===colorCol) ? (c>=0?"up":"dn") : "";
      const align = (i===0) ? "" : " num";
      return `<td class="${cls}${align}">${c}</td>`;
    }).join("");
    if (barCol!=null){
      const w = (Math.abs(r[barCol])/max*100).toFixed(1);
      const v = r[barCol];
      h += `<td><div style="height:8px;border-radius:4px;width:${w}%;background:${v>=0?"#e05d5d":"#3ba776"}"></div></td>`;
    }
    h += "</tr>";
  }
  return h + "</table>";
}
function barRowsTable(rows){ // 近20日净买/净卖榜: [名称, 净额, 次数]
  return simpleTable(rows, ["股票","累计净额(亿)","上榜次数"], 1, 1);
}


// ==== 概念门控 VOTE2 · 构建器(⑨/⑩ 页共用; pfx=""=SC版, "Ths"=同花顺版) ====
  // ---- 概念门控 VOTE2 · 同花顺(聚宽 SC 版在⑩页, 通过 window._setupCpGate 复用本构建器) ----
  function setupGate(cfg){
    const G = cfg.data;
    let GD = null, gSortKey = "rank", gSortAsc = false, gateChart = null, gateCur = -1;
    try {
      const bin = Uint8Array.from(atob(document.getElementById(cfg.b64Id).textContent.trim()),
        c=>c.charCodeAt(0));
      new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("deflate")))
        .text().then(t=>{ GD = JSON.parse(t); initGate(); if (cfg.onReady) cfg.onReady(); });
    } catch(e) { if (cfg.onReady) cfg.onReady(); /* 解压失败也放行下一张, 不互相卡死 */ }
    function zSum(c){ return (c.zt||0)+(c.za||0)+(c.zp||0); }
    function gOrder(){
      const idxs = GD.c.map((c,i)=>i);
      idxs.sort((x,y)=>{
        const cx = GD.c[x], cy = GD.c[y]; let r;
        if (gSortKey==="name") r = cx.n<cy.n?-1:cx.n>cy.n?1:0;
        else if (gSortKey==="zt") r = (cy.zt??-99)-(cx.zt??-99);
        else if (gSortKey==="za") r = (cy.za??-99)-(cx.za??-99);
        else if (gSortKey==="zp") r = (cy.zp??-99)-(cx.zp??-99);
        else if (gSortKey==="tu") r = (cy.tu??-1)-(cx.tu??-1);
        else if (gSortKey==="am") r = (cy.am??-1)-(cx.am??-1);
        else r = (cy.v0-cx.v0) || (zSum(cy)-zSum(cx));
        return gSortAsc ? -r : r;});
      return idxs;
    }
    function fillGateRank(){
      const el = document.getElementById("cpGate"+cfg.pfx+"Rank"); if(!el) return;
      const heads = [["name","概念"],["vote","投票"],["zt","票A z"],["za","票B z"],["zp","票C z"],["tu","换手率"],["am","成交额"],["thr","阈值A/B/C"]];
      const disp = v => v==null?"—":(v/100).toFixed(2);
      let h = "<table><tr>" + heads.map(([k,t])=>
        `<th class='num' style="cursor:pointer" data-gk="${k}">${t}${gSortKey===k?(gSortAsc?" ▲":" ▼"):""}</th>`).join("") + "</tr>";
      for (const i of gOrder()){
        const c = GD.c[i];
        h += `<tr class="cpGateRow" data-gi="${i}" style="cursor:pointer"><td>${c.n}</td>` +
          `<td class='num'>${c.v0}</td><td class='num'>${disp(c.zt)}</td><td class='num'>${disp(c.za)}</td>` +
          `<td class='num'>${disp(c.zp)}</td><td class='num'>${c.tu==null?"—":(c.tu/10).toFixed(2)+"%"}</td>` +
          `<td class='num'>${c.am==null?"—":(c.am/10).toFixed(0)+"亿"}</td>` +
          `<td class='num' style="color:var(--sub)">${(c.th[0]/100).toFixed(2)}/${(c.th[1]/100).toFixed(2)}/${(c.th[2]/100).toFixed(2)}</td></tr>`;
      }
      el.innerHTML = h + "</table>";
      el.querySelectorAll("th[data-gk]").forEach(th => th.onclick = ()=>{
        const k = th.dataset.gk;
        if (gSortKey===k) gSortAsc = !gSortAsc; else { gSortKey = k; gSortAsc = false; }
        fillGateRank(); markGateSel();
      });
      el.querySelectorAll(".cpGateRow").forEach(tr => tr.onclick = ()=>drawGate(+tr.dataset.gi));
    }
    function markGateSel(){
      const el = document.getElementById("cpGate"+cfg.pfx+"Rank"); if(!el) return;
      el.querySelectorAll(".cpGateRow").forEach(tr =>
        tr.style.background = +tr.dataset.gi===gateCur ? "rgba(91,141,239,.18)" : "");
      const sel = document.getElementById("cpGate"+cfg.pfx+"Sel");
      if (sel) sel.value = gateCur;
    }
    function drawGate(i){
      if (!GD) return;
      gateCur = i;
      const c = GD.c[i];
      const VS = GD.vs, dates = GD.d;
      // MA60: 全长滚动, 暖机段自动用更早价格
      const prices = c.p.map(v=>v==null?null:v/10);
      const ma = []; const acc = [];
      for (let j=0;j<dates.length;j++){
        const v = prices[j];
        if (v!=null){ acc.push(v); if (acc.length>60) acc.shift(); }
        ma.push(acc.length>=60 ? +(acc.reduce((s,x)=>s+x,0)/acc.length).toFixed(4) : null);
      }
      // 三票/投票序列从 VS 起存, 对齐全长日期下标
      const votes = dates.map((d,j)=> j>=VS ? c.v[j-VS] : null);
      const mSeg = dates.map((d,j)=> j>=VS && votes[j]!=null && votes[j]>=2 && prices[j]!=null ? [d, prices[j]] : [d, null]);
      const nSeg = dates.map((d,j)=> j>=VS && votes[j]!=null && votes[j]<2 && prices[j]!=null ? [d, prices[j]] : [d, null]);
      // 门控底色分段
      const areas = [];
      let s = -1;
      const on = j => j>=VS && votes[j]!=null && votes[j]>=2;
      for (let j=VS;j<=dates.length;j++){
        const cur = j<dates.length ? on(j) : null;
        if (j===VS){ s=j; continue; }
        if (j<dates.length && cur===on(s)) continue;
        if (on(s)) areas.push([{xAxis:dates[s]},{xAxis:dates[j-1<0?0:j-1]}]);
        s = j;
      }
      const mk = (sel)=>document.getElementById("cpGate"+cfg.pfx+sel);
      mk("Vote").textContent = c.v0;
      mk("Vote").style.color = c.v0>=2 ? "var(--up,#e05d5d)" : "var(--dn,#3ba776)";
      const zf = v => v==null?"—":(v/100).toFixed(2);
      mk("Zt").textContent = zf(c.zt); mk("Za").textContent = zf(c.za); mk("Zp").textContent = zf(c.zp);
      mk("Tu").textContent = c.tu==null?"—":(c.tu/10).toFixed(2)+"%";
      mk("Am").textContent = c.am==null?"—":(c.am/10).toFixed(0)+"亿";
      mk("Thr").textContent = (c.th[0]/100).toFixed(2)+" / "+(c.th[1]/100).toFixed(2)+" / "+(c.th[2]/100).toFixed(2);
      const el = mk(""); if(!el) return;
      el.style.height = "420px";
      if (!gateChart){ gateChart = echarts.init(el, null, {renderer:"canvas"}); CHARTS.push(gateChart); }
      else gateChart.resize();
      const series = [
        {type:"line",name:"等权指数",data:dates.map((d,j)=>[d,prices[j]]),showSymbol:false,
         lineStyle:{color:"#5b8def",width:1.4},itemStyle:{color:"#5b8def"},z:5},
        {type:"line",name:"MA60",data:dates.map((d,j)=>[d,ma[j]]),showSymbol:false,
         lineStyle:{color:"#d29922",width:1,type:"dashed"},itemStyle:{color:"#d29922"},z:5},
        {type:"line",name:"可交易时段",data:mSeg,showSymbol:false,connectNulls:false,
         lineStyle:{color:"#3fb950",width:2.4},itemStyle:{color:"#3fb950"},z:6},
        {type:"line",name:"空仓时段",data:nSeg,showSymbol:false,connectNulls:false,
         lineStyle:{color:"#e74c3c",width:2.4},itemStyle:{color:"#e74c3c"},z:6},
      ];
      const markAreas = areas.slice(0,400).map(([a,b])=>[
        {xAxis:a.xAxis,itemStyle:{color:"rgba(63,185,80,.10)"}},
        {xAxis:b.xAxis,itemStyle:{color:"rgba(63,185,80,.10)"}}]);
      if (markAreas.length) series[0].markArea = {silent:true,data:markAreas};
      gateChart.setOption({
        animation:false,
        tooltip:{trigger:"axis",formatter(ps){
          const j = dates.indexOf(ps[0].axisValue);
          if (j<0) return ps[0].axisValue;
          const hasG = j>=VS;
          const st = (name,z,g)=>`<span style="color:${g?"#3fb950":"#e74c3c"}">${hasG?(g?"开":"关"):"—"}</span> z=${hasG&&z!=null?(z/100).toFixed(2):"—"}`;
          const v = hasG?c.v[j-VS]:null;
          const fg = hasG?(c.fg?c.fg[j-VS]:0):0;
          return `<b>${dates[j]}</b> ${hasG?(v>=2?'<span style="color:#3fb950">可交易</span>':'<span style="color:#e74c3c">空仓</span>')+" · 投票 "+v+"/3":""}<br>` +
            ps.map(p=>p.seriesName+`: ${p.value[1]==null?"—":p.value[1].toFixed(2)}`).join("<br>") + (hasG?"<br>"+
            st("票A 换手率", c.a[j-VS], (fg&4)) + "<br>" +
            st("票B 成交额", c.b[j-VS], (fg&2)) + "<br>" +
            st("票C 价格", c.c[j-VS], (fg&1)):"");
        }},
        grid:{left:56,right:20,top:28,bottom:60},
        xAxis:{type:"category",data:dates,axisLabel:{color:"#8b94a8",fontSize:10}},
        yAxis:{...BASE_OPT.yAxis, axisLine:{onZero:false}, scale:true, name:"等权指数"},
        dataZoom:[{type:"inside",startValue:dates[Math.max(0,VS-5)],endValue:dates[dates.length-1]},
                  {type:"slider",height:18,bottom:8,startValue:dates[Math.max(0,VS-5)],endValue:dates[dates.length-1]}],
        series,
      }, true);
      markGateSel();
    }
    function initGate(){
      const sel = document.getElementById("cpGate"+cfg.pfx+"Sel"); if(!sel) return;
      GD.c.forEach((c,i)=>{
        const op = document.createElement("option");
        op.value = i; op.textContent = c.v0+"票 · "+c.n;
        sel.appendChild(op);
      });
      sel.onchange = ()=>drawGate(+sel.value);
      fillGateRank();
      drawGate(0);
    }
  }
  window._setupCpGate = setupGate;   // ⑩ 页复用同一构建器(绑 SC 版; 构建器自解压 b64, 启动时机无关)

// ============ 页签定义 ============
const PANES = [];

// ---- ① 龙虎榜 ----
PANES.push({id:"bb", name:"① 龙虎榜", render(){
  const B = D.billboard; if(!B.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="readings">
    <div class="reading"><div class="k">最新上榜日</div><div class="v">${B.last_day}</div></div>
    <div class="reading"><div class="k">当日上榜股票数</div><div class="v">${B.last_buy.length}</div></div>
    <div class="reading"><div class="k">覆盖范围</div><div class="v" style="font-size:14px">2016→今 · 全市场</div></div>
  </div>
  <div class="grid2">
    <div class="card"><h3>龙虎榜每日净买卖 <span class="tag">亿元</span></h3>
      <div class="chart" id="bbNet"></div>
      <div class="note">红=净买入(买方营业部金额), 绿=净卖出; 柱为当日上榜净额。</div></div>
    <div class="card"><h3>每日上榜个股数量</h3>
      <div class="chart" id="bbCnt"></div>
      <div class="note">上榜家数激增常伴随情绪过热/异动监管。</div></div>
  </div>
  <div class="grid2">
    <div class="card"><h3>近20个上榜日 · 净买入 TOP15 <span class="tag">累计亿元</span></h3>
      <div id="bbTopBuy"></div></div>
    <div class="card"><h3>近20个上榜日 · 净卖出 TOP15</h3>
      <div id="bbTopSell"></div></div>
  </div>
  <div class="card"><h3>最新上榜日 · 买入额 TOP15 <span class="tag">${B.last_day}</span></h3>
    <div id="bbLast"></div></div>`;
},
draw(){
  const B = D.billboard; if(!B.ok) return;
  const netOpt = applyDefaultZoom({
    tooltip:{trigger:"axis"},legend:{top:0,textStyle:{color:"#8b94a8",fontSize:10}},
    grid:{left:52,right:16,top:28,bottom:40},
    xAxis:BASE_OPT.xAxis,yAxis:BASE_OPT.yAxis,
    series:[{type:"bar",name:"净买入",data:B.net,itemStyle:{color:"#e05d5d"}},
            {type:"bar",name:"净卖出",data:B.sell,itemStyle:{color:"#3ba776"}}]});
  mk("bbNet", netOpt);
  mk("bbCnt", lineOpt([{name:"上榜家数",data:B.stocks,color:"#d9a441",area:true}]));
  document.getElementById("bbTopBuy").innerHTML = barRowsTable(B.top_buy);
  document.getElementById("bbTopSell").innerHTML = barRowsTable(B.top_sell);
  document.getElementById("bbLast").innerHTML = simpleTable(B.last_buy.map(r=>[r[0], r[1], r[2]]), ["股票","买入(亿)","净额(亿)"], 2);
}});

// ---- ② 两融总括 ----
PANES.push({id:"mt", name:"② 两融总括", render(){
  const M = D.mt; if(!M.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="readings">
    <div class="reading"><div class="k">融资余额 (${M.last.date})</div><div class="v">${nf(M.last.bal,0)} 亿 ${M.last.bal_chg!=null?delta(M.last.bal_chg,"亿"):""}</div></div>
    <div class="reading"><div class="k">当日融资买入额</div><div class="v">${nf(M.last.buy,0)} 亿</div></div>
    <div class="reading"><div class="k">融券余额</div><div class="v">${nf(M.last.sec_bal,1)} 亿</div></div>
  </div>
  ${M.pending && M.pending.length ? `<div class="note" style="margin:-4px 0 10px;color:var(--gold)">⏳ ${M.pending.join("、")} 两融数据披露不齐（交易所次日凌晨陆续发布），待补齐后自动上图。</div>` : ""}
  <div class="grid2">
    <div class="card"><h3>两融余额 <span class="tag">亿元</span></h3>
      <div class="chart tall" id="mtBal"></div>
      <div class="note">融资余额=杠杆资金体量; 拐点常滞后/同步于市场情绪顶底。</div></div>
    <div class="card"><h3>融资买入额与日净买入 <span class="tag">亿元</span></h3>
      <div class="chart tall" id="mtBuy"></div>
      <div class="note">净买入=当日买入−前日余额变化近似(官方口径含偿还, 此处为体感口径)。</div></div>
  </div>
  <div class="card"><h3>融券余额 <span class="tag">亿元 · 空头压力代理</span></h3>
    <div class="chart" id="mtSec"></div></div>`;
},
draw(){
  const M = D.mt; if(!M.ok) return;
  mk("mtBal", lineOpt([{name:"融资余额",data:M.bal,color:"#e05d5d",area:true}]));
  mk("mtBuy", lineOpt([{name:"买入额",data:M.buy,color:"#5b8def"},
                       {name:"净买入(近似)",data:M.net_buy,color:"#d9a441"}]));
  mk("mtSec", lineOpt([{name:"融券余额",data:M.sec_bal,color:"#8f7fd6",area:true}]));
}});

// ---- ③ AH 溢价 ----
PANES.push({id:"ah", name:"③ AH 溢价", render(){
  const A = D.ah; if(!A.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="readings">
    <div class="reading"><div class="k">最新交易日</div><div class="v">${A.last_day}</div></div>
    <div class="reading"><div class="k">AH 溢价中位数</div><div class="v">${A.median!=null?((A.median-1)*100).toFixed(1)+"%":"—"}</div></div>
    <div class="reading"><div class="k">覆盖股票对</div><div class="v">${A.count.length?A.count[A.count.length-1][1]:"—"}</div></div>
  </div>
  <div class="card"><h3>AH 溢价中位数走势 <span class="tag">A/H 比价−1, %</span></h3>
    <div class="chart tall" id="ahPrem"></div>
    <div class="note">h_a_comp 已含港币汇率折算; &gt;0 表示 A 股相对 H 股整体更贵(常态区间 +20%~+60%)。</div></div>
  <div class="grid2">
    <div class="card"><h3>A 溢价最深 TOP12 <span class="tag">倍数, 已折汇率</span></h3><div id="ahHigh"></div></div>
    <div class="card"><h3>A 折价/最低溢价 TOP12 <span class="tag">接近 1 = H 更贵或平价</span></h3><div id="ahLow"></div></div>
  </div>`;
},
draw(){
  const A = D.ah; if(!A.ok) return;
  mk("ahPrem", lineOpt([{name:"A/H 溢价 %",data:A.premium,color:"#d9a441",area:true},
                        {name:"股票对数",data:A.count,color:"#55627a",y2:true,dash:true}]));
  const rows = list => simpleTable(list, ["股票","A/H 倍数"], null, 1);
  document.getElementById("ahHigh").innerHTML = rows([...A.high].reverse());
  document.getElementById("ahLow").innerHTML = rows(A.low);
}});

// ---- ④ 交易所概况 ----
PANES.push({id:"et", name:"④ 交易所概况", render(){
  const E = D.exchange; if(!E.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="readings">
    <div class="reading"><div class="k">上海市场成交额 (${E.last_day})</div><div class="v">${E.sh?nf(E.sh.money,0)+" 亿":""}</div></div>
    <div class="reading"><div class="k">深圳市场成交额</div><div class="v">${E.sz?nf(E.sz.money,0)+" 亿":""}</div></div>
    <div class="reading"><div class="k">上证平均 PE</div><div class="v">${E.sh?E.sh.pe:"—"}</div></div>
    <div class="reading"><div class="k">深证平均 PE</div><div class="v">${E.sz?E.sz.pe:"—"}</div></div>
  </div>
  <div class="card"><h3>沪深两市成交额 <span class="tag">亿元</span></h3>
    <div class="chart tall" id="etMoney"></div></div>
  <div class="grid2">
    <div class="card"><h3>平均市盈率 PE</h3><div class="chart" id="etPe"></div></div>
    <div class="card"><h3>换手率 <span class="tag">%</span></h3><div class="chart" id="etTr"></div></div>
  </div>
  <div class="card"><h3>最新一日 · 各板块明细 <span class="tag">${E.last_day}</span></h3>
    <div class="tbl-wrap"><table><tr><th>板块</th><th class="num">成交额(亿)</th><th class="num">平均PE</th><th class="num">换手率%</th></tr>
    ${E.rows.map(r=>`<tr><td>${r[0]}</td><td class="num">${nf(r[1],0)}</td><td class="num">${r[2]}</td><td class="num">${r[3]}</td></tr>`).join("")}
    </table></div></div>`;
},
draw(){
  const E = D.exchange; if(!E.ok) return;
  const M = E.markets;
  mk("etMoney", lineOpt([{name:"上海市场",data:M["上海市场"].money,color:"#5b8def",area:true},
                          {name:"深圳市场",data:M["深圳市场"].money,color:"#e05d5d",area:true}]));
  mk("etPe", lineOpt([{name:"上海市场PE",data:M["上海市场"].pe,color:"#5b8def"},
                       {name:"深圳市场PE",data:M["深圳市场"].pe,color:"#e05d5d"}]));
  mk("etTr", lineOpt([{name:"上海市场换手%",data:M["上海市场"].turnover,color:"#d9a441"},
                       {name:"深圳市场换手%",data:M["深圳市场"].turnover,color:"#8f7fd6"}]));
}});

// ---- ⑤ 北向十大 ----
PANES.push({id:"t10", name:"⑤ 北向十大", render(){
  const T = D.top10; if(!T.ok) return "<div class='card'>数据未生成</div>";
  const lists = T.lists;
  const block = (title, key, note) => {
    const rows = lists[key]||[];
    return `<div class="card"><h3>${title} <span class="tag">${T.last_day}</span></h3>
      <div class="tbl-wrap" style="max-height:360px"><table><tr><th>#</th><th>代码</th><th>名称</th><th class="num">成交总额(亿)</th><th class="num">买入(亿)</th><th class="num">卖出(亿)</th></tr>
      ${rows.map((r,i)=>`<tr><td>${i+1}</td><td>${r[0]}</td><td>${r[1]}</td><td class="num">${r[2]}</td>
        <td class="num">${r[3]!=null?r[3]:"—"}</td><td class="num">${r[4]!=null?r[4]:"—"}</td></tr>`).join("")}
      </table></div><div class="note">${note||""}</div></div>`;
  };
  return `
  <div class="readings">
    <div class="reading"><div class="k">最新披露日</div><div class="v">${T.last_day}</div></div>
    <div class="reading"><div class="k">说明</div><div class="v" style="font-size:12px;font-weight:400">2024-08 起北向不再披露逐日买卖额, 仅披露十大活跃股总额</div></div>
  </div>
  <div class="grid2">${block("沪股通 · 十大成交活跃股","沪股通")}${block("深股通 · 十大成交活跃股","深股通")}</div>
  <div class="grid2">${block("港股通(沪) · 十大","港股通(沪)")}${block("港股通(深) · 十大","港股通(深)")}</div>`;
}});

// ---- ⑥ 额度 ----
PANES.push({id:"qt", name:"⑥ 互联互通额度", render(){
  const Q = D.quota; if(!Q.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="card"><h3>北向资金 净流入 <span class="tag">沪股通+深股通, 亿元</span></h3>
    <div class="chart tall" id="qNetN"></div>
    <div class="note">${Q.note}</div></div>
  <div class="grid2">
    <div class="card"><h3>北向 买卖额 <span class="tag">亿元</span></h3><div class="chart" id="qNorth"></div></div>
    <div class="card"><h3>南向 买卖额 <span class="tag">亿元</span></h3><div class="chart" id="qSouth"></div></div>
  </div>
  <div class="card"><h3>南向资金 净流入 <span class="tag">港股通(沪)+(深), 亿元</span></h3>
    <div class="chart" id="qNetS"></div></div>`;
},
draw(){
  const Q = D.quota; if(!Q.ok) return;
  mk("qNetN", lineOpt([{name:"北向净流入",data:Q.net_north,color:"#e05d5d",area:true}]));
  mk("qNorth", lineOpt([{name:"北向买入",data:Q.n_buy,color:"#e05d5d"},{name:"北向卖出",data:Q.n_sell,color:"#3ba776"}]));
  mk("qSouth", lineOpt([{name:"南向买入",data:Q.s_buy,color:"#5b8def"},{name:"南向卖出",data:Q.s_sell,color:"#d9a441"}]));
  mk("qNetS", lineOpt([{name:"南向净流入",data:Q.net_south,color:"#5b8def",area:true}]));
}});

// ---- ⑦ 结算汇率 ----
PANES.push({id:"rt", name:"⑦ 结算汇率", render(){
  const R = D.rate; if(!R.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="grid2">
    <div class="card"><h3>港股通(沪) · 结算汇价 <span class="tag">HKD→CNY</span></h3>
      <div class="chart" id="rtSH"></div>
      <div class="note">参考汇率=盘中保证金控制线; 结算汇率=收盘后实际换汇价。</div></div>
    <div class="card"><h3>港股通(深) · 结算汇价</h3><div class="chart" id="rtSZ"></div></div>
  </div>
  <div class="card"><h3>结算/参考 汇价差 <span class="tag">% · 汇兑成本代理</span></h3>
    <div class="chart" id="rtSpread"></div>
    <div class="note">差额越大, 当日通过港股通交易承担的隐性汇兑成本越高(买卖均按结算汇率, 与参考价的偏离即保证金波动)。</div></div>`;
},
draw(){
  const R = D.rate; if(!R.ok) return;
  const L = R.links;
  mk("rtSH", lineOpt([{name:"参考汇率(中)",data:L["港股通(沪)"].ref,color:"#5b8def"},
                       {name:"结算汇率(中)",data:L["港股通(沪)"].settle,color:"#e05d5d",dash:true}]));
  mk("rtSZ", lineOpt([{name:"参考汇率(中)",data:L["港股通(深)"].ref,color:"#8f7fd6"},
                       {name:"结算汇率(中)",data:L["港股通(深)"].settle,color:"#d9a441",dash:true}]));
  mk("rtSpread", lineOpt([{name:"港股通(沪) 价差%",data:L["港股通(沪)"].spread_pct,color:"#5b8def"},
                           {name:"港股通(深) 价差%",data:L["港股通(深)"].spread_pct,color:"#d9a441"}]));
}});

// ---- ⑧ 标的变动 ----
PANES.push({id:"cc", name:"⑧ 标的变动", render(){
  const C = D.const; if(!C.ok) return "<div class='card'>数据未生成</div>";
  return `
  <div class="readings">
    <div class="reading"><div class="k">历史累计调入</div><div class="v pos">${C.total_in}</div></div>
    <div class="reading"><div class="k">历史累计调出</div><div class="v dn">${C.total_out}</div></div>
  </div>
  <div class="card"><h3>标的月度调入/调出 <span class="tag">只数</span></h3>
    <div class="chart tall" id="ccBar"></div>
    <div class="note">调入=新纳入沪深港通(外资可买); 调出=剔除(ST/退市/市值不达标等, 外资只能卖不能买)。</div></div>
  <div class="card"><h3>历次大型调整事件 <span class="tag">单日 &gt;100 只</span></h3>
    <div class="tbl-wrap"><table><tr><th>生效日</th><th>通道</th><th>方向</th><th class="num">只数</th></tr>
    ${C.big.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td class="${r[2]==="IN"?"up":"dn"}">${r[2]==="IN"?"调入":"调出"}</td><td class="num">${r[3]}</td></tr>`).join("")}
    </table></div></div>`;
},
draw(){
  const C = D.const; if(!C.ok) return;
  const ccOpt = applyCatZoom({
    tooltip:{trigger:"axis"},legend:{top:0,textStyle:{color:"#8b94a8",fontSize:10}},
    grid:{left:52,right:16,top:28,bottom:40},
    xAxis:{type:"category",data:C.months,axisLabel:{color:"#8b94a8",fontSize:10}},
    yAxis:BASE_OPT.yAxis,
    series:[{type:"bar",name:"调入",data:C.in,itemStyle:{color:"#e05d5d"}},
            {type:"bar",name:"调出",data:C.out,itemStyle:{color:"#3ba776"}}]},
    C.months, (()=>{  // 默认窗口=最近1个月 → 最近2个月度类目
      const d = new Date(Date.now() - 30 * 864e5);
      return d.getFullYear() + "-" + String(d.getMonth()+1).padStart(2,"0");
    })());
  mk("ccBar", ccOpt);
}});

// ---- ⑨ 概念板块 ----
PANES.push({id:"cp", name:"⑨ 概念板块(同花顺)", render(){
  const P = D.concept; if(!P.ok) return "<div class='card'>数据未生成</div>";
  let h = `
  <div class="readings">
    <div class="reading"><div class="k">概念数量</div><div class="v">${P.n_concepts}</div></div>
    <div class="reading"><div class="k">成分快照龄</div><div class="v">${P.snapshot_age_days} 天前</div></div>`;
  if (P.perf_ok) {
    h += `
    <div class="reading"><div class="k">行情覆盖</div><div class="v">${P.perf_start} ~ ${P.perf_day} <span style="font-size:11px;color:var(--sub)">(${P.perf_days} 交易日)</span></div></div>
    <div class="reading"><div class="k">涨跌概念比</div><div class="v">${P.up_ratio}% <span style="font-size:11px;color:var(--sub)">上涨概念占比</span></div></div>`;
  }
  h += `</div>`;
  if (P.perf_ok) {
    h += `
  <div class="card"><h3>概念热力图 · 同花顺 <span class="tag">行=概念(按所选口径降序) · 列=交易日 · 每格=同花顺概念指数当日涨幅% · 红=涨 绿=跌 · 空白=无数据</span></h3>
    <div class="note" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
      <span style="color:var(--sub)">排序</span><span id="cpHeatSort"></span>
      <span style="color:var(--sub)">窗口</span><span id="cpHeatWin"></span>
      <span style="color:var(--sub)">|</span>
      <label style="cursor:pointer"><input type="checkbox" id="cpHeatOnlyNew"> 只看近半年新概念</label>
      <input id="cpHeatQ" placeholder="搜概念名/代码过滤" style="flex:1;min-width:150px;max-width:250px;padding:3px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--bg);color:var(--tx);font-size:12px">
    </div>
    <div class="heat-scroll" id="cpHeatScroll" style="position:relative;width:100%;max-height:780px;overflow-y:auto">
      <div id="cpHeatSpacer" style="position:relative;width:100%">
        <div id="cpHeat" style="position:absolute;left:0;right:0;width:100%"></div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;justify-content:center;margin-top:6px;font-size:10px;color:#8b94a8">
      <span>-5%</span>
      <span style="display:inline-block;width:220px;height:10px;border-radius:5px;background:linear-gradient(to right,#3ba776,#1e2b25,#161b26,#2b1d1d,#e05d5d)"></span>
      <span>+5%</span>
    </div>
    <div id="cpHeatXAxis" style="position:relative;width:100%;height:16px;margin-top:2px;font-size:10px;color:#8b94a8"></div>
    <div class="note">固定色标 ±5%（超出饱和在端点色, 悬停显示真实值）；全部 ${P.board.length} 个概念，滚动时按需渲染可见行（画布保持小尺寸，滚动流畅）；点击色块弹出当日成分股明细；空白格 = 当日无数据。曲线仅含近 250 个交易日（更早历史见行情覆盖）。聚宽口径的概念板块见「⑩ 概念板块(聚宽)」页。</div></div>
  <div class="card"><h3>概念涨跌幅排行 <span class="tag">按成立日期倒序 · 今日 / 5日 / 20日 · 同花顺概念指数 · 点击行查看成分股</span></h3>
    <div class="note" style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
      <label style="cursor:pointer"><input type="checkbox" id="cpShowStart" checked> 按成立日期排序</label>
      <span style="color:var(--sub)">|</span>
      <label style="cursor:pointer"><input type="checkbox" id="cpOnlyNew" title="只看近半年新成立的概念"> 只看近半年新概念</label>
      <span style="flex:1"></span>
      ${P.n_filtered ? `<button id="cpFilterBtn" style="padding:2px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--sub);cursor:pointer;font-size:11px">已剔除 ${P.n_filtered} 个过气/噪音概念 ▾</button>` : ""}
    </div>
    <div class="tbl-wrap"><div id="cpRank"></div></div>
    <div class="note">口径: 同花顺官方概念指数当日涨幅（iFinD 导出, scripts/ingest_ths_concept.py 消化, 免现算、含北交所）; "涨/跌"为成分股口径的当日上涨/下跌家数（北交所无聚宽行情不计入）。点击任意概念行弹出成分股明细。
    默认隐藏: 过气事件板(疫情/俄乌/赛事等)、业绩预告期次板(XX预增)、成分&lt;10 只的噪音板${P.n_zero?`、${P.n_zero} 个成分已清零的下架板`:""}。</div></div>
  ${D.concept_gate_ths && D.concept_gate_ths.ok ? `
  <div class="card"><h3>概念门控 VOTE2 · 同花顺 <span class="tag">${D.concept_gate_ths.day} · ${D.concept_gate_ths.n} 个概念 · 三票取二 · ${D.concept_gate_ths.n_open} 个门控打开</span></h3>
    <div class="note" style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
      <label style="cursor:pointer">概念板块
        <select id="cpGateThsSel" style="padding:3px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--tx);font-size:12px;max-width:280px"></select>
      </label>
      <span style="color:var(--sub)">投票 <b id="cpGateThsVote" style="font-size:15px">—</b></span>
      <span style="color:var(--sub)">票A 换手 z <b id="cpGateThsZt">—</b></span>
      <span style="color:var(--sub)">票B 成交额 z <b id="cpGateThsZa">—</b></span>
      <span style="color:var(--sub)">票C 价格 z <b id="cpGateThsZp">—</b></span>
      <span style="color:var(--sub)">换手率 <b id="cpGateThsTu">—</b></span>
      <span style="color:var(--sub)">成交额 <b id="cpGateThsAm">—</b></span>
      <span style="color:var(--sub)">阈值 A/B/C <b id="cpGateThsThr">—</b></span>
    </div>
    <div class="chart" id="cpGateThs" style="width:100%;height:420px"></div>
    <div class="note">三票逻辑与聚宽版完全同构, 数据源换成同花顺: 成分=885xxx.TI 周快照(含北交所), 票A/B=中证全指日频聚合的换手率/成交额加速度, <b>票C=THS 官方概念指数</b>(ret_concept, 与同花顺软件同口径)相对 MA60 偏离; 阈值按概念自适应标定(scripts/calibrate_concept_gate_ths.py)。至少两票=绿底(可交易)。排行默认按 投票→三票z之和, 点表头改排序列, 点行或下拉切换图表板块。旧聚宽口径(SC 码)版在「⑩ 概念板块(聚宽)」页。</div>
    <div class="tbl-wrap"><div id="cpGateThsRank"></div></div>
    <textarea id="cpGateThsB64" style="display:none">__GATE_B64_THS__</textarea>
  </div>` : ""}`;
  } else {
    h += `<div class="card"><h3>板块涨跌幅</h3><div class="note">
      暂无行情数据。运行 <code>python3 scripts/ingest_ths_concept.py</code> 消化同花顺导出后重建成绩单。</div></div>`;
  }
  return h;
},
draw(){
  const P = D.concept; if(!P.ok) return;
  if (!P.perf_ok) return;

  const fmt = v => v==null ? "—" : (v>0?"+":"")+v.toFixed(2);   // 热力图 tooltip 与排行表共用

  // ---- 热力图: 同花顺官方指数(日更)。聚宽 SC 码等权版在「⑩ 概念板块(聚宽)」 ----
  // setupCpHeat(数据, DOM 后缀, 下钻回调): 两页签共用同一虚拟化渲染逻辑(见共享工厂)。
  // 后缀 "" → cpHeatXxx(同花顺, 本页); "Jq" → cpHeatJqXxx(聚宽, ⑩ 页)。
  const HEAT_SORTS = {3:"今日%", 4:"5日%", 5:"20日%", 6:"成员数", "-2":"成立日期"};
  const HEAT_WINS = [10, 20, 60];
  // ---- 虚拟化: 画布只画可见行, 外层容器用占位层撑出全量高度负责滚动 ----
  // 背景: 全量 377 行在 Retina 下画布高 19792px, 超过 GPU 纹理上限 16384, 合成器被迫
  //       切块重光栅化 → 滚动卡顿(主线程 rAF 仍是 60fps, 卡在合成器侧, 难以用 JS 剖析发现)。
  // 方案: 占位层撑出全量高度(原生滚动条与全量渲染一致); 画布绝对定位到窗口首行的真实坐标,
  //       高度 = 窗口行数 × 行高(可视行 + 上下缓冲), 只把窗口内的行喂给 ECharts。
  //       滚动时跨行才重绘, 同窗口内什么都不做 → 画布始终只有 ~1400px 高, 远低于纹理上限。
  const ROW_H = 26, HEAT_TOP = 6, HEAT_BOTTOM = 58;    // 首行 y 偏移 / 底部留白(x 轴 + 色标已外置, 仅留间距); 单行概念名标签
  const HEAT_VIEW_MAX = 780;                            // = .heat-scroll max-height
  const HEAT_BUF = 6;                                   // 可视区上下各预留的缓冲行数
  window._heatRedraws = window._heatRedraws || [];      // 各实例重绘函数注册表(window resize 用)
  function setupCpHeat(HP, sfx, drill){
    // HP = {board, dates, curve} 与 D.concept 同构
    if (!document.getElementById("cpHeat" + sfx)) return;
    const heat = {sort: 3, win: 20};    // 默认: 按"今日%"降序 · 近 20 个交易日
    let heatChart = null;
    const heatView = {first: -1};       // 渲染窗口: 窗口首行下标(-1 = 尚未渲染)
    const id = sel => document.getElementById("cpHeat" + sfx + sel);
    function heatOrder(){
      // 过滤(近半年新概念 + 搜索框) → 排序, 返回 board 下标有序数组(即热力图自上而下的行序)
      const onlyNew = id("OnlyNew") && id("OnlyNew").checked;
      const q = (id("Q")?.value || "").trim().toLowerCase();
      const cutoff = Date.now() - 183 * 864e5;
      let idx = HP.board.map((r,i)=>i).filter(i=>{
        const r = HP.board[i];
        if (onlyNew && +new Date(r[2]) < cutoff) return false;
        if (q && !(String(r[1]).toLowerCase().includes(q) || String(r[0]).toLowerCase().includes(q))) return false;
        return true;});
      const k = heat.sort;
      idx.sort((a,b)=>{
        if (k === -2) return HP.board[b][2].localeCompare(HP.board[a][2]) || a-b;   // 成立日期倒序(最新在前)
        const va = HP.board[a][k], vb = HP.board[b][k];
        return (va==null?1:vb==null?-1:(vb-va)) || a-b;});
      return idx;
    }
    function drawCpHeat(force){
      const el = id(""); if(!el) return;
      const sc = id("Scroll");
      const order = heatOrder();
      const total = order.length;
      // ---- 几何: 占位层撑出全量高度(原生滚动条长度与全量渲染一致) ----
      const fullH = HEAT_TOP + total * ROW_H + HEAT_BOTTOM;   // 全量文档高度(含首尾留白)
      const sp = id("Spacer");
      if (!sp) return;                        // 卡片 DOM 不完整(页面重建竞态)时静默跳过
      sp.style.height = fullH + "px";
      const viewH = Math.min(HEAT_VIEW_MAX, fullH);           // 容器实际可视高度
      const visRows = Math.max(1, Math.ceil(viewH / ROW_H));  // 可视区能容纳的行数
      const nRows = Math.min(total, visRows + HEAT_BUF * 2);  // 窗口行数 = 可视行 + 上下缓冲
      // 滚动位置 → 窗口首行。以"缓冲行数"领先滚动, 使可视区上方也保留已渲染的行(向上滚不白屏)
      const st = sc ? sc.scrollTop : 0;
      const topRow = Math.max(0, (st - HEAT_TOP) / ROW_H);    // 可视区顶边对应的行号(小数)
      let first = Math.max(0, Math.min(Math.floor(topRow) - HEAT_BUF, total - nRows));
      // 画布绝对定位在全量坐标中: 首行的 y = HEAT_TOP + first*ROW_H。滚动容器自己负责滚动,
      // 画布就像全量渲染时那样"待在原地", 只不过只画了窗口内的行 → 行永远落在正确位置, 无跳变。
      const rows = order.slice(first, first + nRows).map(i=>HP.board[i]);
      const nD = Math.min(heat.win, HP.dates.length);
      const dates = HP.dates.slice(-nD), d0 = HP.dates.length - nD;
      const yCats = rows.map(r=>r[1]);   // 纵轴只显示概念名(代码在 tooltip 里)
      const data = [];   // [xIndex, yIndex, value] 窗口内逐格, null 不入 data(空白格)
      rows.forEach((r,y)=>{
        const cur = HP.curve[r[0]] || [];
        for (let j=0;j<nD;j++){
          const v = cur[d0+j];
          if (v!=null) data.push([j, y, v]);
        }});
      const sameWindow = (first === heatView.first) && !force;
      heatView.first = first;
      el.style.top = (HEAT_TOP + first * ROW_H) + "px";   // 绝对定位: 画布顶边 = 首行真实位置
      el.style.height = (rows.length * ROW_H) + "px";
      if (sameWindow) return;                              // 同一窗口(仅滚动余数变化): 位置不变, 不重绘
      if (!heatChart){ heatChart = echarts.init(el, null, {renderer:"canvas"}); CHARTS.push(heatChart); }
      else heatChart.resize();
      heatChart.setOption({
        tooltip:{trigger:"item", confine:true,
          formatter(ps){
          const pv = ps; if(!pv || !pv.value) return "";
          const r = rows[pv.value[1]];
          const v = pv.value[2];
          return `<b>${r[0]} ${r[1]}</b> · ${HP.dates[d0+pv.value[0]]}<br>` +
            `当日涨幅 <span class="${v>0?"up":v<0?"dn":""}" style="font-weight:600">${(v>0?"+":"")+v.toFixed(2)}%</span><br>` +
            `近5日/20日/成员: ${fmt(r[4])}% / ${fmt(r[5])}% / ${r[6]}只` +
            `<br><span style="color:#8b94a8">点击查看当日成分股</span>`;}},
        grid:{left:170,right:22,top:0,bottom:0,containLabel:false},
        xAxis:{type:"category",data:dates,splitArea:{show:true},
          axisLine:{show:false},axisTick:{show:false},axisLabel:{show:false}},
        yAxis:{type:"category",data:yCats,inverse:true,
          axisLine:{show:false},axisTick:{show:false},
          axisLabel:{color:"#dde3ee",fontSize:12,fontWeight:600,width:158,overflow:"truncate"}},
        visualMap:{show:false,type:"continuous",min:-5,max:5,
          inRange:{color:["#3ba776","#1e2b25","#161b26","#2b1d1d","#e05d5d"]}},
        series:[{type:"heatmap",data,
          progressive:4000,
          itemStyle:{borderColor:"#0e1117",borderWidth:1},
          emphasis:{itemStyle:{borderColor:"#5b8def",borderWidth:1.5,shadowColor:"rgba(91,141,239,.6)",shadowBlur:6}}}]
      }, true);
      heatChart.off("click");
      heatChart.on("click", ps=>{
        const y = ps.value && ps.value[1];
        if (y!=null && rows[y]) drill(rows[y][0], HP.dates[d0 + ps.value[0]]); });
      // x 轴日期条(独立于画布, 滚动时固定可见): 与画布 grid 同参数, 每列居中一个标签, 抽样显示
      const xa = id("XAxis");
      if (xa){
        const GL = 170, GR = 22;                            // = grid left/right
        const step = Math.max(1, Math.ceil(nD / 16));       // 最多约 16 个标签, 与原 axisLabel interval 一致
        const w = Math.max(0, (xa.clientWidth - GL - GR) / Math.max(1, nD));
        let hh = `<div style="position:absolute;left:0;top:0;bottom:0;width:${GL}px"></div>`;
        for (let j = 0; j < nD; j += step){
          hh += `<div style="position:absolute;top:0;width:${w}px;left:${GL + j * w}px;text-align:center;overflow:visible;white-space:nowrap">${dates[j].slice(5)}</div>`;
        }
        xa.innerHTML = hh;
      }
    }
    // 滚动 → 重算窗口。每帧最多算一次; 跨行才重绘, 同窗口内只平移(rAF 级轻量)
    let heatScrollRaf = 0;
    const sc = id("Scroll");
    if (sc && !sc._heatBound){
      sc._heatBound = true;
      sc.addEventListener("scroll", ()=>{
        if (heatScrollRaf) return;
        heatScrollRaf = requestAnimationFrame(()=>{ heatScrollRaf = 0; drawCpHeat(false); });
      }, {passive: true});
    }
    // 排序/窗口/过滤控件: pill 按钮, 状态存实例闭包; 切换后只同步高亮不重建 DOM
    const sortBox = id("Sort"), winBox = id("Win");
    const pillCss = on => "padding:2px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--sub);cursor:pointer;font-size:11px" +
      (on ? ";color:#fff;background:#2563eb;border-color:#2563eb" : "");
    function syncCtl(){
      sortBox && sortBox.querySelectorAll("button").forEach(b=>{ b.style.cssText = pillCss(+b.dataset.k === heat.sort); });
      winBox && winBox.querySelectorAll("button").forEach(b=>{ b.style.cssText = pillCss(+b.dataset.n === heat.win); });
    }
    if (sortBox){
      sortBox.innerHTML = "";
      Object.entries(HEAT_SORTS).forEach(([k,label])=>{
        k = +k;
        const b = document.createElement("button");
        b.className = "pill"; b.textContent = label; b.dataset.k = k;
        b.onclick = ()=>{ heat.sort = k; syncCtl(); drawCpHeat(true); };
        sortBox.appendChild(b);
      });
    }
    if (winBox){
      winBox.innerHTML = "";
      HEAT_WINS.forEach(n=>{
        const b = document.createElement("button");
        b.className = "pill"; b.textContent = `${n}日`; b.dataset.n = n;
        b.onclick = ()=>{ heat.win = n; syncCtl(); drawCpHeat(true); };
        winBox.appendChild(b);
      });
    }
    // 过滤/换排序后回到顶部: 行序变了, 旧滚动位置没有意义
    const chk = id("OnlyNew");
    if (chk) chk.onchange = ()=>{ if (sc) sc.scrollTop = 0; drawCpHeat(true); };
    const q = id("Q");
    if (q){ let t; q.oninput = ()=>{ clearTimeout(t); t = setTimeout(()=>{ if (sc) sc.scrollTop = 0; drawCpHeat(true); }, 250); }; }
    // 窗口尺寸变化: 画布宽度/x 轴列宽都要重算, 强制重绘(首个实例负责绑定全局 resize)
    if (!window._heatResizeBound){
      window._heatResizeBound = true;
      let t; window.addEventListener("resize", ()=>{ clearTimeout(t); t = setTimeout(()=>{ (window._heatRedraws||[]).forEach(fn=>fn()); }, 150); });
    }
    window._heatRedraws.push(()=>drawCpHeat(true));
    syncCtl();
    drawCpHeat(true);
  }
  setupCpHeat(P, "", openConceptModal);

  // 排行表: [code,name,start,r1,r5,r20,成员,涨,跌] 可按列排序, 默认按成立日期倒序(最新在前)
  const cell = v => v==null ? "—" : `<span class="${v>0?"up":v<0?"dn":""}">${fmt(v)}%</span>`;
  const rows = P.board;
  let sortKey = -2, sortDir = -1;   // -2 = 成立日期列(字符串比较)
  const HEADS = ["成立日","今日%","5日%","20日%","成员","涨/跌"];
  const isStr = k => k===-2;        // 日期列按字符串比较(ISO 格式天然有序)
  function renderTable(){
    const onlyNew = document.getElementById("cpOnlyNew") && document.getElementById("cpOnlyNew").checked;
    const cutoff = Date.now() - 183 * 864e5;   // 近半年
    const vis = rows.map((r,i)=>i).filter(i=>!onlyNew || +new Date(rows[i][2]) >= cutoff);
    const idx = vis.sort((a,b)=>{
      const va = rows[a][Math.abs(sortKey)], vb = rows[b][Math.abs(sortKey)];
      let c;
      if (isStr(sortKey)) c = sortDir<0 ? vb.localeCompare(va) : va.localeCompare(vb);
      else c = (va==null?1:vb==null?-1:(sortDir<0? vb-va : va-vb));
      return c || a-b;});
    let h = "<table><tr>" + "<th>代码</th>" + HEADS.map((t,i)=>
      `<th class='num' style="cursor:pointer" data-k="${i===0?-2:i+2}">${t}${sortKey===(i===0?-2:i+2)?(sortDir<0?" ▼":" ▲"):""}</th>`).join("") + "</tr>";
    for (const ri of idx){
      const r = rows[ri];
      const ud = `<span class="up">${r[7]}</span>/<span class="dn">${r[8]}</span>`;
      h += `<tr class="cpRow" data-code="${r[0]}" style="cursor:pointer"><td>${r[0]} ${r[1]}</td>` +
        `<td class='num'>${r[2]}</td><td class='num'>${cell(r[3])}</td><td class='num'>${cell(r[4])}</td><td class='num'>${cell(r[5])}</td>` +
        `<td class='num'>${r[6]}</td><td class='num'>${ud}</td></tr>`;
    }
    document.getElementById("cpRank").innerHTML = h + "</table>";
    document.querySelectorAll("#cpRank .cpRow").forEach(tr =>
      tr.onclick = ()=>openConceptModal(tr.dataset.code));
  }
  renderTable();
  document.querySelectorAll("#cpRank th[data-k]").forEach(th =>
    th.onclick = ()=>{ const k = +th.dataset.k;
      if (sortKey===k) sortDir = -sortDir; else {sortKey=k; sortDir=-1;} renderTable(); });
  const chkStart = document.getElementById("cpShowStart");
  if (chkStart) chkStart.onchange = ()=>{   // 取消勾选 = 回到按今日涨跌幅排序
    sortKey = chkStart.checked ? -2 : 3; sortDir = -1; renderTable(); };
  const chkNew = document.getElementById("cpOnlyNew");
  if (chkNew) chkNew.onchange = renderTable;
  const fBtn = document.getElementById("cpFilterBtn");
  if (fBtn) fBtn.onclick = ()=>{
    let m = document.getElementById("cpFilterModal");
    if (!m){
      m = document.createElement("div"); m.id = "cpFilterModal";
      m.style.cssText = "display:none;position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:99;align-items:center;justify-content:center";
      const reasons = [...new Set(P.filtered.map(r=>r[3]))];
      m.innerHTML = `<div style="background:var(--card);border:1px solid var(--bd);border-radius:12px;max-width:720px;width:92%;max-height:80vh;display:flex;flex-direction:column">
        <div style="display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-bottom:1px solid var(--bd)">
          <b style="font-size:14px">已剔除的概念 (${P.filtered.length} 个)</b>
          <button style="background:none;border:none;color:var(--sub);font-size:18px;cursor:pointer" onclick="document.getElementById('cpFilterModal').style.display='none'">✕</button></div>
        <div style="overflow:auto;padding:6px 14px 14px">
          ${reasons.map(rs=>{
            const items = P.filtered.filter(r=>r[3]===rs);
            return `<div style="margin:8px 0"><div class="note" style="color:var(--gold)">${rs} · ${items.length} 个</div>
              <div style="font-size:12px;line-height:1.9">${items.map(r=>`${r[0]}<span style="color:var(--sub)">(${r[2]})</span>`).join("、")}</div></div>`;
          }).join("")}
          <div class="note">如需恢复某概念: 编辑 <code>scripts/build_jq_extra_dashboard.py</code> 中的 STALE_CONCEPTS / MIN_CONCEPT_MEMBERS 后重跑。</div>
        </div></div>`;
      document.body.appendChild(m);
      m.onclick = e => { if (e.target===m) m.style.display="none"; };
    }
    m.style.display = m.style.display==="flex" ? "none" : "flex";
  };

  // 概念成分股下钻弹窗(两个页签共用, 按 src 区分成份来源)
  let modal = document.getElementById("cpModal");
  if (!modal){
    modal = document.createElement("div"); modal.id = "cpModal";
    modal.style.cssText = "display:none;position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:99;overflow:auto";
    modal.innerHTML = `<div style="background:var(--card);border:1px solid var(--bd);border-radius:12px;max-width:760px;width:92%;max-height:80vh;display:flex;flex-direction:column;margin:6vh auto;box-shadow:0 12px 48px rgba(0,0,0,.5)">
      <div style="display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-bottom:1px solid var(--bd);position:sticky;top:0;background:var(--card);z-index:1">
        <b id="cpModalTitle" style="font-size:14px"></b>
        <button id="cpModalClose" style="background:none;border:none;color:var(--sub);font-size:18px;cursor:pointer">✕</button></div>
      <div id="cpModalBody" style="overflow:auto;padding:6px 14px 14px"></div></div>`;
    document.body.appendChild(modal);
    modal.onclick = e => { if (e.target===modal || e.target.id==="cpModalClose") modal.style.display="none"; };
  }
  function openConceptModal(code, date, src){
    const list = P.members[code] || [];
    const nm = c => P.stock_names[c] || c;
    // 聚宽页的概念码不在 THS board 里, 两个 board 都查
    const cname = (P.board.find(r=>r[0]===code) || (D.concept_jq && D.concept_jq.board.find(r=>r[0]===code)) || [])[1] || "";
    // 带日期 = 热力图点击, 服务端现查当日涨跌排行; 不带 = 排行表点击, 用内嵌最新快照
    if (date){
      const body = document.getElementById("cpModalBody");
      document.getElementById("cpModalTitle").textContent = `${code} ${cname} · ${date} 成分股涨跌`;
      // 首次点击后预取最新日, 后续点击秒开(端点本身 <10ms)
      body.innerHTML = `<div class="note">加载中…</div>`;
      modal.style.display = "flex";
      fetch(`/api/jq_extra/concept_members?code=${encodeURIComponent(code)}&date=${date}` +
            (src ? `&src=${src}` : ""))   // src=jq → 用聚宽旧成分表(⑩ 页下钻)
        .then(r=>r.json()).then(d=>{
          if (!d.ok){ body.innerHTML = `<div class="note">${d.error||"查询失败"}</div>`; return; }
          const cell = v => v==null ? `<span style="color:var(--sub)">停牌/无行情</span>`
            : `<span class="${v>0?"up":v<0?"dn":""}">${fmt(v)}%</span>`;
          body.innerHTML =
            `<table><tr><th style="text-align:center">股票代码</th><th style="text-align:center">股票名称</th><th style="text-align:center">${d.date} 涨跌幅</th></tr>` +
            d.rows.map(r=>`<tr><td style="text-align:center">${r[0]}</td><td style="text-align:center">${r[1]}</td><td style="text-align:center">${cell(r[2])}</td></tr>`).join("") +
            `</table>` +
            `<div class="note">${d.date} 上涨 ${d.up} / 有行情 ${d.n_traded} / 成分 ${d.n_members} 只（成分名单为最新快照）</div>`;
        }).catch(e=>{ body.innerHTML = `<div class="note">请求失败: ${e}</div>`; });
      return;
    }
    const nm2 = c => nm(c);
    document.getElementById("cpModalTitle").textContent = `${code} ${cname} · 成分股 (${list.length} 只) · 今日/5日涨跌幅`;
    const n1 = list.filter(r=>r[1]!=null && r[1]>0).length;
    const body2 = list.slice().sort((a,b)=>(b[1]??-99)-(a[1]??-99));
    document.getElementById("cpModalBody").innerHTML =
      simpleTable(body2.map(r=>[`${r[0]} ${nm2(r[0])}`,
        r[1]==null?"—":`<span class="${r[1]>0?"up":r[1]<0?"dn":""}">${fmt(r[1])}%</span>`,
        r[2]==null?"—":`<span class="${r[2]>0?"up":r[2]<0?"dn":""}">${fmt(r[2])}%</span>`,
        r[3]]), ["股票","今日%","5日%","5日上涨"], 1) +
      `<div class="note">今日上涨 ${n1} / ${list.length} 只</div>`;
    modal.style.display = "flex";
  }

  // 概念门控 VOTE2 · 同花顺(构建器 setupGate 已提升到顶层, 此处只负责启动 THS 版)
  if (D.concept_gate_ths && D.concept_gate_ths.ok)
    setupGate({data: D.concept_gate_ths, b64Id: "cpGateThsB64", pfx: "Ths"});
}});

// ---- ⑩ 概念板块(聚宽) ----
// 与 ⑨ 页共用同一渲染机械(热力图虚拟化/排行表/门控 setupGate/下钻弹窗)。
// setupGate 构建器已提升到顶层; 此页以 SC 配置绑定门控, 热力图用聚宽 Jq 后缀 DOM。
PANES.push({id:"cpjq", name:"⑩ 概念板块(聚宽)", render(){
  const J = D.concept_jq;
  if (!J || !J.ok || !J.perf_ok) return `<div class="card">数据未生成。需要旧聚宽概念存量文件:
    <code>concept_list.csv / concept_members_latest.csv / market_concept_stock_daily.csv</code>。</div>`;
  let h = `
  <div class="readings">
    <div class="reading"><div class="k">概念数量</div><div class="v">${J.n_concepts}</div></div>
    <div class="reading"><div class="k">行情覆盖</div><div class="v">${J.perf_start} ~ ${J.perf_day} <span style="font-size:11px;color:var(--sub)">(${J.perf_days} 交易日)</span></div></div>
    <div class="reading"><div class="k">涨跌概念比</div><div class="v">${J.up_ratio}% <span style="font-size:11px;color:var(--sub)">上涨概念占比</span></div></div>
    <div class="reading"><div class="k">口径</div><div class="v" style="font-size:12px;font-weight:400">成分股等权日涨跌 (SC 码)</div></div>
  </div>
  <div class="card"><h3>概念热力图 · 聚宽等权 <span class="tag">行=概念(按所选口径降序) · 列=交易日 · 每格=成分股等权当日涨幅% · 红=涨 绿=跌 · 色标 ±20%(超出饱和) · 空白=无数据</span></h3>
    <div class="note" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
      <span style="color:var(--sub)">排序</span><span id="cpHeatJqSort"></span>
      <span style="color:var(--sub)">窗口</span><span id="cpHeatJqWin"></span>
      <span style="color:var(--sub)">|</span>
      <label style="cursor:pointer"><input type="checkbox" id="cpHeatJqOnlyNew"> 只看近半年新概念</label>
      <input id="cpHeatJqQ" placeholder="搜概念名/代码过滤" style="flex:1;min-width:150px;max-width:250px;padding:3px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--bg);color:var(--tx);font-size:12px">
    </div>
    <div class="heat-scroll" id="cpHeatJqScroll" style="position:relative;width:100%;max-height:780px;overflow-y:auto">
      <div id="cpHeatJqSpacer" style="position:relative;width:100%">
        <div id="cpHeatJq" style="position:absolute;left:0;right:0;width:100%"></div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;justify-content:center;margin-top:6px;font-size:10px;color:#8b94a8">
      <span>-20%</span>
      <span style="display:inline-block;width:220px;height:10px;border-radius:5px;background:linear-gradient(to right,#3ba776,#1e2b25,#161b26,#2b1d1d,#e05d5d)"></span>
      <span>+20%</span>
    </div>
    <div id="cpHeatJqXAxis" style="position:relative;width:100%;height:16px;margin-top:2px;font-size:10px;color:#8b94a8"></div>
    <div class="note">旧聚宽概念(SC 码)存档版: 成分快照冻结在停抓日(2026-11-18), 概念集合不再新增; 个股行情仍在日更, 等权涨跌每日照常计算。同花顺官方概念指数口径见「⑨ 概念板块(同花顺)」页。</div></div>
  ${D.concept_gate && D.concept_gate.ok ? `
  <div class="card"><h3>概念门控 VOTE2 · 聚宽SC码 <span class="tag">${D.concept_gate.day} · ${D.concept_gate.n} 个概念 · 三票取二 · ${D.concept_gate.n_open} 个门控打开 · 停更提示: SC 概念成分已停抓, 数据截至 parquet 最新日</span></h3>
    <div class="note" style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
      <label style="cursor:pointer">概念板块
        <select id="cpGateSel" style="padding:3px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--tx);font-size:12px;max-width:280px"></select>
      </label>
      <span style="color:var(--sub)">投票 <b id="cpGateVote" style="font-size:15px">—</b></span>
      <span style="color:var(--sub)">票A 换手 z <b id="cpGateZt">—</b></span>
      <span style="color:var(--sub)">票B 成交额 z <b id="cpGateZa">—</b></span>
      <span style="color:var(--sub)">票C 价格 z <b id="cpGateZp">—</b></span>
      <span style="color:var(--sub)">换手率 <b id="cpGateTu">—</b></span>
      <span style="color:var(--sub)">成交额 <b id="cpGateAm">—</b></span>
      <span style="color:var(--sub)">阈值 A/B/C <b id="cpGateThr">—</b></span>
    </div>
    <div class="chart" id="cpGate" style="width:100%;height:420px"></div>
    <div class="note">三票同大盘 vote2: 票A 换手率加速度、票B 成交额加速度 (开/关阈值按概念自适应标定, 见「阈值 A/B/C」, 来源 scripts/calibrate_concept_gate.py, 训练窗 2025-01~2026-06 最大化门控策略 Sharpe)、票C 价格相对 MA60 偏离(成分等权指数); 至少两票=绿底(可交易), 否则红底(空仓)。排行默认按 投票→三票z之和, 点表头改排序列, 点行或下拉切换图表板块。<b>此卡片为旧聚宽口径存档, 每日更新请看⑨页同花顺版。</b></div>
    <div class="tbl-wrap"><div id="cpGateRank"></div></div>
    <textarea id="cpGateB64" style="display:none">__GATE_B64__</textarea>
  </div>` : ""}`;
  return h;
},
draw(){
  const J = D.concept_jq;
  if (!J || !J.ok || !J.perf_ok) return;
  const fmt = v => v==null ? "—" : (v>0?"+":"")+v.toFixed(2);
  // 热力图虚拟化机械与 ⑨ 页 setupCpHeat 同源(此页绑定聚宽实例)
  const HEAT_SORTS = {3:"今日%", 4:"5日%", 5:"20日%", 6:"成员数", "-2":"成立日期"};
  const HEAT_WINS = [10, 20, 60];
  const ROW_H = 26, HEAT_TOP = 6, HEAT_BOTTOM = 58;
  const HEAT_VIEW_MAX = 780, HEAT_BUF = 6;
  window._heatRedraws = window._heatRedraws || [];
  function setupCpHeatJq(){
    const heat = {sort: 3, win: 20};
    let heatChart = null;
    const heatView = {first: -1};
    const id = sel => document.getElementById("cpHeatJq" + sel);
    function heatOrder(){
      const onlyNew = id("OnlyNew") && id("OnlyNew").checked;
      const q = (id("Q")?.value || "").trim().toLowerCase();
      const cutoff = Date.now() - 183 * 864e5;
      let idx = J.board.map((r,i)=>i).filter(i=>{
        const r = J.board[i];
        if (onlyNew && +new Date(r[2]) < cutoff) return false;
        if (q && !(String(r[1]).toLowerCase().includes(q) || String(r[0]).toLowerCase().includes(q))) return false;
        return true;});
      const k = heat.sort;
      idx.sort((a,b)=>{
        if (k === -2) return J.board[b][2].localeCompare(J.board[a][2]) || a-b;
        const va = J.board[a][k], vb = J.board[b][k];
        return (va==null?1:vb==null?-1:(vb-va)) || a-b;});
      return idx;
    }
    function drawCpHeat(force){
      const el = id(""); if(!el) return;
      const sc = id("Scroll");
      const order = heatOrder();
      const total = order.length;
      const fullH = HEAT_TOP + total * ROW_H + HEAT_BOTTOM;
      const sp = id("Spacer");
      if (!sp) return;
      sp.style.height = fullH + "px";
      const viewH = Math.min(HEAT_VIEW_MAX, fullH);
      const visRows = Math.max(1, Math.ceil(viewH / ROW_H));
      const nRows = Math.min(total, visRows + HEAT_BUF * 2);
      const st = sc ? sc.scrollTop : 0;
      const topRow = Math.max(0, (st - HEAT_TOP) / ROW_H);
      let first = Math.max(0, Math.min(Math.floor(topRow) - HEAT_BUF, total - nRows));
      const rows = order.slice(first, first + nRows).map(i=>J.board[i]);
      const nD = Math.min(heat.win, J.dates.length);
      const dates = J.dates.slice(-nD), d0 = J.dates.length - nD;
      const yCats = rows.map(r=>r[1]);
      const data = [];
      rows.forEach((r,y)=>{
        const cur = J.curve[r[0]] || [];
        for (let j=0;j<nD;j++){
          const v = cur[d0+j];
          if (v!=null) data.push([j, y, v]);
        }});
      const sameWindow = (first === heatView.first) && !force;
      heatView.first = first;
      el.style.top = (HEAT_TOP + first * ROW_H) + "px";
      el.style.height = (rows.length * ROW_H) + "px";
      if (sameWindow) return;
      if (!heatChart){ heatChart = echarts.init(el, null, {renderer:"canvas"}); CHARTS.push(heatChart); }
      else heatChart.resize();
      heatChart.setOption({
        tooltip:{trigger:"item", confine:true,
          formatter(ps){
          const pv = ps; if(!pv || !pv.value) return "";
          const r = rows[pv.value[1]];
          const v = pv.value[2];
          return `<b>${r[0]} ${r[1]}</b> · ${J.dates[d0+pv.value[0]]}<br>` +
            `当日涨幅 <span class="${v>0?"up":v<0?"dn":""}" style="font-weight:600">${(v>0?"+":"")+v.toFixed(2)}%</span><br>` +
            `近5日/20日/成员: ${fmt(r[4])}% / ${fmt(r[5])}% / ${r[6]}只` +
            `<br><span style="color:#8b94a8">点击查看当日成分股</span>`;}},
        grid:{left:170,right:22,top:0,bottom:0,containLabel:false},
        xAxis:{type:"category",data:dates,splitArea:{show:true},
          axisLine:{show:false},axisTick:{show:false},axisLabel:{show:false}},
        yAxis:{type:"category",data:yCats,inverse:true,
          axisLine:{show:false},axisTick:{show:false},
          axisLabel:{color:"#dde3ee",fontSize:12,fontWeight:600,width:158,overflow:"truncate"}},
        visualMap:{show:false,type:"continuous",min:-20,max:20,
          inRange:{color:["#3ba776","#1e2b25","#161b26","#2b1d1d","#e05d5d"]}},
        series:[{type:"heatmap",data,
          progressive:4000,
          itemStyle:{borderColor:"#0e1117",borderWidth:1},
          emphasis:{itemStyle:{borderColor:"#5b8def",borderWidth:1.5,shadowColor:"rgba(91,141,239,.6)",shadowBlur:6}}}]
      }, true);
      heatChart.off("click");
      heatChart.on("click", ps=>{
        const y = ps.value && ps.value[1];
        if (y!=null && rows[y]) openCpJqModal(rows[y][0], J.dates[d0 + ps.value[0]]); });
      const xa = id("XAxis");
      if (xa){
        const GL = 170, GR = 22;
        const step = Math.max(1, Math.ceil(nD / 16));
        const w = Math.max(0, (xa.clientWidth - GL - GR) / Math.max(1, nD));
        let hh = `<div style="position:absolute;left:0;top:0;bottom:0;width:${GL}px"></div>`;
        for (let j = 0; j < nD; j += step){
          hh += `<div style="position:absolute;top:0;width:${w}px;left:${GL + j * w}px;text-align:center;overflow:visible;white-space:nowrap">${dates[j].slice(5)}</div>`;
        }
        xa.innerHTML = hh;
      }
    }
    let heatScrollRaf = 0;
    const sc = id("Scroll");
    if (sc && !sc._heatBound){
      sc._heatBound = true;
      sc.addEventListener("scroll", ()=>{
        if (heatScrollRaf) return;
        heatScrollRaf = requestAnimationFrame(()=>{ heatScrollRaf = 0; drawCpHeat(false); });
      }, {passive: true});
    }
    const sortBox = id("Sort"), winBox = id("Win");
    const pillCss = on => "padding:2px 10px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--sub);cursor:pointer;font-size:11px" +
      (on ? ";color:#fff;background:#2563eb;border-color:#2563eb" : "");
    function syncCtl(){
      sortBox && sortBox.querySelectorAll("button").forEach(b=>{ b.style.cssText = pillCss(+b.dataset.k === heat.sort); });
      winBox && winBox.querySelectorAll("button").forEach(b=>{ b.style.cssText = pillCss(+b.dataset.n === heat.win); });
    }
    if (sortBox){
      sortBox.innerHTML = "";
      Object.entries(HEAT_SORTS).forEach(([k,label])=>{
        k = +k;
        const b = document.createElement("button");
        b.className = "pill"; b.textContent = label; b.dataset.k = k;
        b.onclick = ()=>{ heat.sort = k; syncCtl(); drawCpHeat(true); };
        sortBox.appendChild(b);
      });
    }
    if (winBox){
      winBox.innerHTML = "";
      HEAT_WINS.forEach(n=>{
        const b = document.createElement("button");
        b.className = "pill"; b.textContent = `${n}日`; b.dataset.n = n;
        b.onclick = ()=>{ heat.win = n; syncCtl(); drawCpHeat(true); };
        winBox.appendChild(b);
      });
    }
    const chk = id("OnlyNew");
    if (chk) chk.onchange = ()=>{ if (sc) sc.scrollTop = 0; drawCpHeat(true); };
    const q = id("Q");
    if (q){ let t; q.oninput = ()=>{ clearTimeout(t); t = setTimeout(()=>{ if (sc) sc.scrollTop = 0; drawCpHeat(true); }, 250); }; }
    if (!window._heatResizeBound){
      window._heatResizeBound = true;
      let t; window.addEventListener("resize", ()=>{ clearTimeout(t); t = setTimeout(()=>{ (window._heatRedraws||[]).forEach(fn=>fn()); }, 150); });
    }
    window._heatRedraws.push(()=>drawCpHeat(true));
    syncCtl();
    drawCpHeat(true);
  }
  setupCpHeatJq();

  // 概念成分股下钻弹窗: 与⑨页同弹窗壳, 聚宽概念名称查 J.board + 下钻走聚宽旧成分表
  let modal = document.getElementById("cpModal");
  if (!modal){
    modal = document.createElement("div"); modal.id = "cpModal";
    modal.style.cssText = "display:none;position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:99;overflow:auto";
    modal.innerHTML = `<div style="background:var(--card);border:1px solid var(--bd);border-radius:12px;max-width:760px;width:92%;max-height:80vh;display:flex;flex-direction:column;margin:6vh auto;box-shadow:0 12px 48px rgba(0,0,0,.5)">
      <div style="display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-bottom:1px solid var(--bd);position:sticky;top:0;background:var(--card);z-index:1">
        <b id="cpModalTitle" style="font-size:14px"></b>
        <button id="cpModalClose" style="background:none;border:none;color:var(--sub);font-size:18px;cursor:pointer">✕</button></div>
      <div id="cpModalBody" style="overflow:auto;padding:6px 14px 14px"></div></div>`;
    document.body.appendChild(modal);
    modal.onclick = e => { if (e.target===modal || e.target.id==="cpModalClose") modal.style.display="none"; };
  }
  function openCpJqModal(code, date){
    const cname = (J.board.find(r=>r[0]===code) || [])[1] || "";
    const body = document.getElementById("cpModalBody");
    document.getElementById("cpModalTitle").textContent = `${code} ${cname} · ${date} 成分股涨跌`;
    body.innerHTML = `<div class="note">加载中…</div>`;
    modal.style.display = "flex";
    fetch(`/api/jq_extra/concept_members?code=${encodeURIComponent(code)}&date=${date}&src=jq`)
      .then(r=>r.json()).then(d=>{
        if (!d.ok){ body.innerHTML = `<div class="note">${d.error||"查询失败"}</div>`; return; }
        const cell = v => v==null ? `<span style="color:var(--sub)">停牌/无行情</span>`
          : `<span class="${v>0?"up":v<0?"dn":""}">${fmt(v)}%</span>`;
        body.innerHTML =
          `<table><tr><th style="text-align:center">股票代码</th><th style="text-align:center">股票名称</th><th style="text-align:center">${d.date} 涨跌幅</th></tr>` +
          d.rows.map(r=>`<tr><td style="text-align:center">${r[0]}</td><td style="text-align:center">${r[1]}</td><td style="text-align:center">${cell(r[2])}</td></tr>`).join("") +
          `</table>` +
          `<div class="note">${d.date} 上涨 ${d.up} / 有行情 ${d.n_traded} / 成分 ${d.n_members} 只（成分名单为停抓前快照）</div>`;
      }).catch(e=>{ body.innerHTML = `<div class="note">请求失败: ${e}</div>`; });
  }

  // 概念门控 VOTE2 · 聚宽SC: 复用顶层 setupGate 构建器(⑨ 页 draw 已把它挂到 window)
  if (D.concept_gate && D.concept_gate.ok){
    const boot = window._setupCpGate;
    if (boot) boot({data: D.concept_gate, b64Id: "cpGateB64", pfx: ""});
  }
}});

// ============ 渲染 ============
document.getElementById("genTime").textContent = new Date().toLocaleString("zh-CN");
const tabsEl = document.getElementById("tabs");
const panesEl = document.getElementById("panes");
let rendered = {};
function show(i){
  tabsEl.querySelectorAll("button").forEach((b,j)=>b.classList.toggle("on", j===i));
  panesEl.querySelectorAll(".pane").forEach((p,j)=>p.classList.toggle("on", j===i));
  if(!rendered[i]){
    rendered[i]=true;
    const html = PANES[i].render();
    panesEl.children[i].innerHTML = html;
    if (PANES[i].draw) PANES[i].draw();
  }
  CHARTS.forEach(c=>c.resize());
}
PANES.forEach((p,i)=>{
  const b = document.createElement("button");
  b.textContent = p.name; b.onclick = ()=>show(i);
  tabsEl.appendChild(b);
  const d = document.createElement("div"); d.className = "pane"; panesEl.appendChild(d);
});
show(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
