#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中证800 日内做T批量回测（复用 t_intraday.py 策略内核，适配宽聚数据格式）
================================================================================
数据源:
  分钟K线: /Volumes/Elements/宽聚数据/minute/<YYYY-MM-DD>.csv （每天一个文件, 800只×240根1分钟bar）
  日频K线: data/csi800_jq/csi800_jq_stock_daily.csv             （聚宽日频, 含OHLC）

策略（先卖后买做T, 给底仓降成本）:
  1) 卖出: 分钟收盘 >= 当日累计VWAP + k_sell*ATR → 下一分钟开盘卖出底仓
           （涨幅>=5%的强势日不做; 涨停附近不卖, 防封板卖不出/卖飞）
  2) 买回: 价格回落到 VWAP - k_buy*ATR → 下一分钟开盘买回（跌停不买）
  3) 止损(新增): 持T仓期间价格冲高超过 卖价 + stop_atr*ATR → 立即接回认赔,
                 防止"卖飞后一路不回头, 扛到尾盘巨亏"
  4) 尾盘保护: 14:30 后价格回到卖价±eps 内即保本接回; 14:55 仍有T仓则强平
无未来函数: 信号看当分钟收盘、下一分钟开盘成交; ATR 用 T-1 日及以前的 14日TR均值。

用法:
  python3 scripts/test_intraday_csi800.py                          # 最近20个交易日, 默认参数
  python3 scripts/test_intraday_csi800.py --days 10                # 最近10个交易日
  python3 scripts/test_intraday_csi800.py --codes 000001.SZ,600519.SH
  python3 scripts/test_intraday_csi800.py --stop-atr 1.0           # 开启T腿止损
  python3 scripts/test_intraday_csi800.py --amt 20000              # 按金额定仓位(默认100股/笔)
  python3 scripts/test_intraday_csi800.py --k-sell 0.4 --k-buy 0.15
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_DIR = "/Volumes/Elements/宽聚数据/minute"
DAY_CSV = os.path.join(ROOT, "data", "csi800_jq", "csi800_jq_stock_daily.csv")

# 聚宽后缀(.XSHE/.XSHG) → 通达信后缀(.SZ/.SH)。分钟文件用聚宽代码, 日频CSV用通达信代码, 需要对齐
_SUF = {".XSHE": ".SZ", ".XSHG": ".SH"}


def jq_to_td(code: str) -> str:
    """000001.XSHE → 000001.SZ"""
    for k, v in _SUF.items():
        if code.endswith(k):
            return code[: -len(k)] + v
    return code


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_days() -> pd.DataFrame:
    """读日频CSV, 前置算好每只股票每日的 ATR14 和 前收盘价。
    ATR = TR的14日滚动均值再 shift(1) —— 当日信号只用到 T-1 及以前的信息, 无未来函数。
    注意 shift 必须按 code 分组做, 整体 shift 会把上一只股票的值串进来。"""
    d = pd.read_csv(DAY_CSV, encoding="utf-8-sig",
                    usecols=["代码", "dt", "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)"])
    d = d.rename(columns={"代码": "code", "dt": "date", "开盘价(元)": "open",
                          "最高价(元)": "high", "最低价(元)": "low", "收盘价(元)": "close"})
    d["date"] = pd.to_datetime(d["date"]).dt.date
    d["code"] = d["code"].astype(str).str.zfill(9)  # '000001.SZ'
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    # 前收盘（按组shift, 用于算涨幅/涨跌停判断）
    d["prev_close"] = d.groupby("code")["close"].shift(1)
    # 昨日振幅 amp_y = (昨高-昨低)/昨收 —— 候选过滤用: 波动太小的票做T差价覆盖不了费用
    amp = (d["high"] - d["low"]) / d["prev_close"]
    d["amp_y"] = amp.groupby(d["code"]).shift(1)
    # TR = max(高-低, |高-昨收|, |低-昨收|), 三者取大, 含跳空
    pc = d["prev_close"]
    tr = pd.concat([d["high"] - d["low"],
                    (d["high"] - pc).abs(),
                    (d["low"] - pc).abs()], axis=1).max(axis=1)
    # 14日TR均值, 再shift(1) → 当日ATR不含当日
    atr = tr.groupby(d["code"]).transform(lambda s: s.rolling(14, min_periods=1).mean())
    d["ATR"] = atr.groupby(d["code"]).shift(1)
    return d


def list_minute_files(days_back: int) -> list:
    """按文件名列出最近N个交易日（文件名即日期, 天然有序且已排除非交易日）"""
    fs = sorted(f for f in os.listdir(MIN_DIR) if f.endswith(".csv"))
    return fs[-days_back:] if days_back else fs


# ---------------------------------------------------------------------------
# 交易费用（与实盘A股口径一致）
# ---------------------------------------------------------------------------
def fee_sell(amount: float) -> float:
    """卖出: 佣金万3(最低5元) + 印花税万5 + 过户费十万1"""
    return max(amount * 3e-4, 5) + amount * 5e-4 + amount * 1e-5


def fee_buy(amount: float) -> float:
    """买入: 佣金万3(最低5元) + 过户费十万1"""
    return max(amount * 3e-4, 5) + amount * 1e-5


# ---------------------------------------------------------------------------
# 单日回测（一个分钟文件 → 当日800只股票各自独立做T, 互不影响）
# ---------------------------------------------------------------------------
def backtest_day(day_file: str, day_df: pd.DataFrame,
                 k_sell=0.3, k_buy=0.1, shares=100, amt=None,
                 limit_guard=True, strong_filter=True, tail_relax=True,
                 stop_atr=None, up_lim=0.095, dn_lim=-0.095, eps=0.001) -> list:
    """day_df: 该日日频行(索引=code, 含ATR/prev_close)。返回该日全部成交记录。"""
    day = day_file[:-4]  # '2026-07-03.csv' → '2026-07-03'
    m = pd.read_csv(os.path.join(MIN_DIR, day_file),
                    usecols=["code", "open", "high", "low", "close", "volume", "时间"])
    m = m[m["volume"] > 0].copy()  # 剔除停牌/无成交bar
    m["dt"] = pd.to_datetime(m["时间"])
    m["td_code"] = m["code"].map(jq_to_td)
    atr_map = day_df["ATR"].to_dict()
    pc_map = day_df["prev_close"].to_dict()

    t1430 = pd.Timestamp("14:30").time()
    t1455 = pd.Timestamp("14:55").time()
    trades = []
    for code, g in m.groupby("td_code"):
        atr, pc = atr_map.get(code), pc_map.get(code)
        if atr is None or (isinstance(atr, float) and np.isnan(atr)) or not pc or pc <= 0:
            continue  # 日频缺这只(新上市等) → 没有ATR/昨收, 无法定义阈值, 跳过
        g = g.sort_values("dt").reset_index(drop=True)
        n = len(g)
        if n < 20:
            continue  # bar太少(盘中停牌半天等), 无统计意义

        # 日内累计VWAP: 用典型价(高+低+收)/3 加权成交量累计 —— 锚定当日"公允价"
        tp = (g["high"] + g["low"] + g["close"]) / 3
        cv = (tp * g["volume"]).cumsum() / g["volume"].cumsum()
        closes = g["close"].to_numpy()
        opens = g["open"].to_numpy()
        times = g["dt"].dt.time.to_numpy()

        # 按金额定仓位: 仓位=amt/卖价 取整到100股; amt=None时用固定shares股
        sh = shares if amt is None else max(100, int(amt / (closes[0] * 1.02) / 100) * 100)

        pos, sell_px, sell_i, sell_sh = 0, 0.0, -1, 0
        for i in range(n - 1):
            c, nxt_o = closes[i], opens[i + 1]  # 信号看当分钟收盘, 成交在下一分钟开盘
            chg = c / pc - 1                    # 相对昨收涨幅(判断涨停/强势)
            t = times[i]
            if pos == 0:
                # ---- 卖出条件: 冲破 VWAP + k_sell*ATR ----
                if strong_filter and chg >= 0.05:
                    continue  # 强势日过滤: 已涨5%+ 大概率趋势股, 做T容易卖飞
                if c >= cv[i] + k_sell * atr:
                    if limit_guard and chg >= up_lim:
                        continue  # 涨停附近不卖
                    sell_px, sell_i, sell_sh = nxt_o, i + 1, sh
                    pos = 1
            else:
                # ---- 买回/止损判定（同一分钟只可能触发一个）----
                done, px, why = False, 0.0, ""
                if stop_atr is not None and c >= sell_px + stop_atr * atr:
                    px, done, why = nxt_o, True, "stop"  # 止损: 冲高认赔, 割掉T腿
                elif tail_relax and t >= t1430 and c <= sell_px * (1 + eps):
                    px, done, why = nxt_o, True, "flat"  # 尾盘放宽: 回到卖价附近保本接回
                elif c <= cv[i] - k_buy * atr:
                    if chg <= dn_lim:
                        continue  # 跌停不买(接飞刀)
                    px, done, why = nxt_o, True, "target"  # 正常回落到位, 获利买回
                if done:
                    gp = (sell_px - px) * sell_sh
                    f = fee_sell(sell_px * sell_sh) + fee_buy(px * sell_sh)
                    trades.append(dict(day=day, code=code, sell=round(sell_px, 3), buy=round(px, 3),
                                       shares=sell_sh, gross=round(gp, 2), fee=round(f, 2),
                                       net=round(gp - f, 2), forced=False, reason=why,
                                       sell_t=str(times[sell_i])[:5], buy_t=str(times[i + 1])[:5]))
                    pos = 0
        if pos == 1:
            # 尾盘强平: 优先用14:55那根bar的收盘价, 找不到就用最后一根bar
            i_end = int(np.where(times == t1455)[0][0]) if (times == t1455).any() else n - 1
            last_c = closes[i_end]
            gp = (sell_px - last_c) * sell_sh
            f = fee_sell(sell_px * sell_sh) + fee_buy(last_c * sell_sh)
            trades.append(dict(day=day, code=code, sell=round(sell_px, 3), buy=round(last_c, 3),
                               shares=sell_sh, gross=round(gp, 2), fee=round(f, 2),
                               net=round(gp - f, 2), forced=True, reason="force",
                               sell_t=str(times[sell_i])[:5], buy_t=str(times[i_end])[:5]))
    return trades


# ---------------------------------------------------------------------------
# 汇总输出
# ---------------------------------------------------------------------------
def summarize(t: pd.DataFrame, files: list, args) -> None:
    win, los = t[t.net > 0], t[t.net <= 0]
    pf = win.net.sum() / abs(los.net.sum()) if los.net.sum() != 0 else np.inf
    print("=" * 68)
    cfg = (f"k_sell={args.k_sell} k_buy={args.k_buy} "
           f"{'stop=%sATR' % args.stop_atr if args.stop_atr else '无止损'} "
           f"仓位={'%d元/笔' % args.amt if args.amt else '%d股/笔' % args.shares}")
    print(f"做T回测 [{files[0][:-4]} ~ {files[-1][:-4]}]  {cfg}")
    print("=" * 68)
    print(f"交易笔数     : {len(t)}   覆盖股票: {t.code.nunique()}  触发天数: {t.day.nunique()}")
    print(f"净盈亏(合计) : {t.net.sum():>12,.0f} 元  (毛利 {t.gross.sum():,.0f} - 费用 {t.fee.sum():,.0f})")
    print(f"胜率         : {len(win)/len(t)*100:.1f}%   PF(盈亏比): {pf:.2f}   笔均: {t.net.mean():,.0f} 元")
    nrm, fcd = t[~t.forced], t[t.forced]
    for name, g in [("正常回合", nrm), ("尾盘强平", fcd)]:
        if len(g):
            wr = (g.net > 0).mean() * 100
            print(f"  {name}     : {len(g):>5}笔 ({len(g)/len(t)*100:.0f}%)  净 {g.net.sum():>10,.0f} 元  胜率 {wr:.0f}%")
    if args.stop_atr:
        st = t[t.reason == "stop"]
        if len(st):
            print(f"  止损单     : {len(st):>5}笔 ({len(st)/len(t)*100:.0f}%)  净 {st.net.sum():>10,.0f} 元")
    print(f"最大单笔亏损 : {t.net.min():,.0f} 元")
    daily = t.groupby("day")["net"].agg(["sum", "count"])
    daily.columns = ["当日净盈亏(元)", "笔数"]
    daily["胜率%"] = (t[t.net > 0].groupby("day")["net"].count() / daily["笔数"] * 100).round(0)
    print("\n分日明细:")
    print(daily.round(0).to_string())


def main():
    ap = argparse.ArgumentParser(description="中证800 日内做T回测（宽聚分钟数据）")
    ap.add_argument("--days", type=int, default=20, help="最近N个交易日")
    ap.add_argument("--codes", default="", help="只测指定股票, 逗号分隔(通达信码, 如 000001.SZ)")
    ap.add_argument("--k-sell", type=float, default=0.3, help="卖出阈值: VWAP上方 k_sell*ATR")
    ap.add_argument("--k-buy", type=float, default=0.1, help="买回阈值: VWAP下方 k_buy*ATR")
    ap.add_argument("--stop-atr", type=float, default=None, help="T腿止损: 冲高超过卖价+N*ATR即认赔")
    ap.add_argument("--shares", type=int, default=100, help="固定每笔股数(与--amt二选一)")
    ap.add_argument("--amt", type=int, default=None, help="按金额定仓位: 每笔约N元(取整到100股)")
    ap.add_argument("--min-amp", type=float, default=0.04,
                    help="候选过滤: 昨日振幅(昨高-昨低)/昨收 >= N 才做T, 0=关")
    ap.add_argument("--out", default="", help="成交明细CSV输出路径")
    args = ap.parse_args()

    t0 = time.time()
    files = list_minute_files(args.days)
    print(f"分钟数据: {len(files)} 个交易日 ({files[0][:-4]} ~ {files[-1][:-4]})")

    # 日频只取回测当天需要的行（ATR已在load_days用T-1信息算好）
    all_days = load_days()
    dates_needed = {pd.Timestamp(f[:-4]).date() for f in files}
    day_rows = all_days[all_days["date"].isin(dates_needed)]
    if args.codes:
        keep = set(args.codes.split(","))
        day_rows = day_rows[day_rows["code"].isin(keep)]

    # 候选过滤: 昨日振幅 >= min_amp 才纳入做T（波动太小的票差价覆盖不了费用）
    if args.min_amp > 0:
        n0 = len(day_rows)
        day_rows = day_rows[day_rows["amp_y"] >= args.min_amp]
        n_days = day_rows["date"].nunique() or 1
        print(f"候选过滤: 昨日振幅>={args.min_amp:.0%} → 日均 {len(day_rows)/n_days:.0f} 只 "
              f"(过滤前 {n0/n_days:.0f} 只/日)")
    by_date = {pd.Timestamp(dt).strftime("%Y-%m-%d"): g.set_index("code")
               for dt, g in day_rows.groupby("date")}
    print(f"日频行: {len(day_rows)}（ATR14/前收 已前置计算）")

    # 逐日回测: 分钟文件IO是瓶颈(外接盘), 单进程顺序读反而比多进程抢盘稳
    all_trades = []
    for f in files:
        g = by_date.get(f[:-4])
        if g is None:
            continue  # 日频缺这天(数据错位), 跳过
        all_trades.extend(backtest_day(f, g, k_sell=args.k_sell, k_buy=args.k_buy,
                                       shares=args.shares, amt=args.amt,
                                       stop_atr=args.stop_atr))

    t = pd.DataFrame(all_trades)
    if t.empty:
        print("无成交")
        return
    summarize(t, files, args)
    if args.out:
        t.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"\n成交明细 → {args.out}")
    print(f"\n耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
