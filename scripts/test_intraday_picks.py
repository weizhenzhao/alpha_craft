#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
选股模型 × 日内做T 叠加回测（top5 底仓 + 持有期每日做T增强）
================================================================================
流程（与 QMT 实盘口径一致）:
  1) 信号日 T 收盘后: 读 predict_csi300_linear.csv（无大盘门控），按
     predicted_future_return 取当日 top5 作为底仓候选。
  2) 持有日 D=T+1 开盘: 买入 5 只底仓（每只 --amt 元），持有 --hold-days 个交易日,
     期满当日收盘卖出。
  3) 持有期内每个交易日: 对仍持有的票跑 test_intraday_csi800.backtest_day 做T内核
     （VWAP冲高卖→回落买回, 14:55强平）, 同一 (日,票) 只做一腿 100 股单位的T。

收益拆成两层汇报:
  底仓收益  = 每笔底仓 round-trip 净收益率（选股α, 含买卖费用）
  做T增强   = T腿净盈亏 ÷ 该笔底仓成本（bp）——衡量"做T给选股策略加了多少肉"

数据源:
  分钟K线: /Volumes/Elements/宽聚数据/minute_csi300/<YYYY-MM-DD>.csv（170天, 300只）
  日频K线: data/csi300_jq/csi300_jq_stock_daily.csv（ATR14/昨收/振幅 前置计算）
  选股  : data/predict/predict_csi300_linear.csv（每日top5, 通达信代码）

用法:
  python3 scripts/test_intraday_picks.py                        # 全程, 持有5日, 2万/只, 默认振幅过滤4%
  python3 scripts/test_intraday_picks.py --hold-days 1          # 只做 T+1 当日
  python3 scripts/test_intraday_picks.py --start 2026-06-01 --end 2026-07-03
  python3 scripts/test_intraday_picks.py --stop-atr 1.0         # T腿止损
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import test_intraday_csi800 as base  # 复用做T内核 + 数据加载  # noqa: E402

# 把数据源从 csi800 切到 csi300（backtest_day/load_days 都在调用时读模块全局, 热替换即生效）
MIN_DIR = "/Volumes/Elements/宽聚数据/minute_csi300"
DAY_CSV = os.path.join(ROOT, "data", "csi300_jq", "csi300_jq_stock_daily.csv")
PRED_CSV = os.path.join(ROOT, "data", "predict", "predict_csi300_linear.csv")


def load_picks(pred_csv: str) -> dict[str, list[str]]:
    """predict CSV → {信号日: [top5 通达信代码]}（文件本身已按预测值降序, 每日5行）。"""
    p = pd.read_csv(pred_csv, usecols=["dt", "代码", "predicted_future_return"])
    p = p.sort_values(["dt", "predicted_future_return"], ascending=[True, False])
    out: dict[str, list[str]] = {}
    for dt, g in p.groupby("dt"):
        out[str(dt)[:10]] = g["代码"].astype(str).tolist()[:5]
    return out


def main():
    ap = argparse.ArgumentParser(description="top5 选股 × 日内做T 叠加回测")
    ap.add_argument("--start", default=None, help="持有日起始 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="持有日结束 YYYY-MM-DD")
    ap.add_argument("--hold-days", type=int, default=5, help="底仓持有交易日数")
    ap.add_argument("--amt", type=int, default=20000, help="每只底仓投入金额(元)")
    ap.add_argument("--k-sell", type=float, default=0.3)
    ap.add_argument("--k-buy", type=float, default=0.1)
    ap.add_argument("--stop-atr", type=float, default=None)
    ap.add_argument("--min-amp", type=float, default=0.04,
                    help="候选过滤: 昨日振幅(昨高-昨低)/昨收>=N 才做T(实测+8bp增强), 0=关")
    ap.add_argument("--vote2-gate", action="store_true",
                    help="按 VOTE2 门控过滤信号（门控关闭的信号日不开仓, 实盘口径）")
    ap.add_argument("--gate-hybrid", action="store_true",
                    help="混合模式: 底仓照常每日买top5, 但只在 门控(D-1)=关 的持有日做T"
                         "（弱市做T磨成本, 强市纯持有吃趋势; 门控用前一日状态防未来函数）")
    ap.add_argument("--out", default="", help="T腿成交明细CSV输出路径")
    args = ap.parse_args()

    t0 = time.time()
    # ---- 热替换数据源到 csi300 ----
    base.MIN_DIR = MIN_DIR
    base.DAY_CSV = DAY_CSV

    # ---- 交易日历 = 分钟文件名（天然有序、只含有数据的交易日）----
    # 过滤 ._YYYY-MM-DD.csv 之类的 macOS 元数据垃圾文件（外接盘常见）
    import re
    cal = sorted(f[:-4] for f in os.listdir(MIN_DIR)
                 if re.fullmatch(r"\d{4}-\d{2}-\d{2}", f[:-4]))
    if args.start:
        cal = [d for d in cal if d >= args.start]
    if args.end:
        cal = [d for d in cal if d <= args.end]
    print(f"持有日日历: {len(cal)} 天 ({cal[0]} ~ {cal[-1]})")

    # ---- 选股: 信号日 = 持有日的前一个交易日 ----
    picks_map = load_picks(PRED_CSV)
    cal_set = set(cal)
    sig_of = {}  # 持有日 → 信号日
    for i, d in enumerate(cal):
        if i > 0 and cal[i - 1] in picks_map:
            sig_of[d] = cal[i - 1]

    # ---- 展开底仓: (信号日, 代码) → 持有日集合 [T+1, T+hold_days] ----
    # t_days: 每笔底仓在各持有日做T（同一(日,票)去重, 防两笔信号重叠时重复做T）
    # VOTE2 门控(可选): 复刻 qmt_trader._vote2_gate 的三票投票口径, 关闭的信号日不开仓
    gate = {}
    if args.vote2_gate:
        from factor_gen.qmt_trader import _vote2_gate
        gate = _vote2_gate()
        n_open = sum(1 for s_ in picks_map if gate.get(s_, True))
        print(f"VOTE2 门控: 信号日开启 {n_open}/{len(picks_map)} 天(关闭日不开仓)")
    base_rows = []   # 底仓 round-trip
    t_tasks = {}     # 持有日 → set(代码)
    for sig, codes in sorted(picks_map.items()):
        if args.vote2_gate and not gate.get(sig, True):
            continue  # 门控关闭 → 该信号日空仓, 无底仓无做T
        # 该信号日之后的前 hold_days 个持有日
        hold = []
        j = None
        try:
            j = cal.index(sig)  # 信号日必须也在日历里才有 T+1
        except ValueError:
            continue
        hold = cal[j + 1: j + 1 + args.hold_days]
        if not hold:
            continue
        for c in codes:
            base_rows.append(dict(sig=sig, code=c, entry_day=hold[0], exit_day=hold[-1]))
            for d in hold:
                t_tasks.setdefault(d, set()).add(c)
    n_base = len(base_rows)
    print(f"底仓笔数: {n_base} ({n_base and len(picks_map)} 个信号日 × 5 只, 持有{args.hold_days}日)")
    print(f"做T任务: {sum(len(v) for v in t_tasks.values())} 个 (日,票) 组合, 覆盖 {len(t_tasks)} 天")

    # ---- 日频: ATR/昨收/振幅（csi300 panel, 只需持有日行）----
    all_days = base.load_days()
    hold_df = all_days[all_days["date"].isin({pd.Timestamp(d).date() for d in cal})]
    daily = {pd.Timestamp(dt).strftime("%Y-%m-%d"): g.set_index("code")
             for dt, g in hold_df.groupby("date")}
    px = {}  # (day, code) → open/close, 算底仓进出场价
    for d in cal:
        g = daily.get(d)
        if g is None:
            continue
        for c, row in g.iterrows():
            px[(d, c)] = (float(row["open"]), float(row["close"]))

    # ---- 混合模式的门控序列: 持有日 D 只看 D-1 的门控状态（开盘前已知, 无未来函数）----
    gate_series = {}
    if args.gate_hybrid:
        from factor_gen.qmt_trader import _vote2_gate
        g_all = _vote2_gate()
        # D-1 = 日历上 D 的前一个交易日（用全量信号日历, 不只是持有日）
        sig_days = sorted(g_all.keys())
        prev_map = {d: sig_days[i - 1] if i > 0 else None for i, d in enumerate(sig_days)}
        gate_series = {d: g_all.get(prev_map.get(d), True) for d in cal}
        n_t = sum(1 for d in cal if not gate_series[d])
        print(f"混合模式: 门控(前一日)关闭、执行做T的持有日 {n_t}/{len(cal)} 天")

    # ---- 逐日做T（只对当日仍持有的票跑内核; 混合模式下仅弱市日做T）----
    all_t_trades = []
    for d in cal:
        if args.gate_hybrid and gate_series.get(d, True):
            continue  # 门控开(强市) → 纯持有, 不做T
        codes = t_tasks.get(d)
        if not codes:
            continue
        g = daily.get(d)
        if g is None:
            continue
        g = g[g.index.isin(codes)]
        if args.min_amp > 0:
            g = g[g["amp_y"] >= args.min_amp]
        if g.empty:
            continue
        all_t_trades.extend(base.backtest_day(f"{d}.csv", g,
                                              k_sell=args.k_sell, k_buy=args.k_buy,
                                              amt=args.amt, stop_atr=args.stop_atr))
    t = pd.DataFrame(all_t_trades)

    # ---- 底仓 round-trip 收益 ----
    b = pd.DataFrame(base_rows)
    entries, rets, fees_b = [], [], []
    for _, r in b.iterrows():
        eo = px.get((r["entry_day"], r["code"]), (np.nan, np.nan))[0]
        xc = px.get((r["exit_day"], r["code"]), (np.nan, np.nan))[1]
        if not np.isfinite(eo) or not np.isfinite(xc) or eo <= 0:
            rets.append(np.nan)
            entries.append(np.nan)
            fees_b.append(np.nan)
            continue
        sh = max(100, int(args.amt / eo / 100) * 100)
        fee = base.fee_buy(eo * sh) + base.fee_sell(xc * sh)
        entries.append(eo * sh)
        rets.append((xc * sh - eo * sh - fee) / (eo * sh))
        fees_b.append(fee)
    b["cost"] = entries
    b["base_ret"] = rets
    b["base_fee"] = fees_b
    b_ok = b.dropna(subset=["base_ret"])
    print(f"底仓有效笔数: {len(b_ok)}/{len(b)}（无效=进出场日缺行情）")

    # ---- 做T增强归因: T净盈亏挂回对应底仓笔 ----
    # (日,票) → 该日T净盈亏；再按持有日反查回底仓(一笔底仓可能多日多腿T)
    t_pnl_by_dc = t.groupby(["day", "code"])["net"].sum().to_dict() if not t.empty else {}
    t_pnl_by_sig = {}
    for _, r in b_ok.iterrows():
        s = 0.0
        for d in cal:
            if r["entry_day"] <= d <= r["exit_day"]:
                s += t_pnl_by_dc.get((d, r["code"]), 0.0)
        t_pnl_by_sig[(r["sig"], r["code"])] = s
    b_ok = b_ok.copy()
    b_ok["t_pnl"] = [t_pnl_by_sig.get((s, c), 0.0) for s, c in zip(b_ok["sig"], b_ok["code"])]
    b_ok["t_enh_bp"] = b_ok["t_pnl"] / b_ok["cost"] * 1e4  # 做T增强, bp of 底仓成本

    # ---- 汇总 ----
    print()
    print("=" * 72)
    print(f"选股×做T 叠加回测 [{cal[0]} ~ {cal[-1]}]  "
          f"持有{args.hold_days}日, {args.amt}元/只, k_sell={args.k_sell} k_buy={args.k_buy}")
    print("=" * 72)
    n = len(b_ok)
    br = b_ok["base_ret"]
    print(f"── 底仓层（选股α, 无门控）──")
    print(f"  笔数 {n}   平均收益 {br.mean()*100:.3f}%/笔   胜率 {(br>0).mean()*100:.1f}%   "
          f"中位 {br.median()*100:.3f}%")
    daily_base = b_ok.groupby("sig")["base_ret"].mean()  # 每信号日等权
    print(f"  信号日 {len(daily_base)} 天   日均α {daily_base.mean()*100:.4f}%   "
          f"累计(日均×天数) {daily_base.sum()*100:.2f}%")
    print(f"── 做T层（T腿增强）──")
    if not t.empty:
        win, los = t[t.net > 0], t[t.net <= 0]
        pf = win.net.sum() / abs(los.net.sum()) if los.net.sum() != 0 else np.inf
        print(f"  T笔数 {len(t)}   净盈亏 {t.net.sum():+,.0f} 元   胜率 {(t.net>0).mean()*100:.1f}%   PF {pf:.2f}")
        print(f"  强平 {(t.forced).sum()} 笔 ({t.forced.mean()*100:.0f}%)   "
              f"强平亏损 {t[t.forced].net.sum():+,.0f} 元")
        enh = b_ok["t_enh_bp"]
        print(f"  增强幅度: 笔均 {enh.mean():+.1f}bp / 底仓成本   "
              f"累计 {b_ok['t_pnl'].sum()/b_ok['cost'].sum()*1e4:+.0f}bp（按总成本加权）")
        print(f"  做T有增强的底仓占比: {(enh>0).mean()*100:.0f}%   拖累占比: {(enh<0).mean()*100:.0f}%")
    else:
        print("  无T成交")
    tot = b_ok["base_ret"].sum() * 1e4 + (b_ok["t_pnl"].sum() / b_ok["cost"].mean() if len(b_ok) else 0)
    print(f"── 合成视角 ──")
    print(f"  底仓总α {br.sum()*1e4:+.0f}bp(逐笔加总) + 做T总增强 "
          f"{b_ok['t_pnl'].sum()/ (b_ok['cost'].sum()/max(len(b_ok),1)) *1e4:+.0f}bp(折算每笔) "
          f"≈ {br.sum()*1e4 + b_ok['t_pnl'].sum()/(b_ok['cost'].sum()/max(len(b_ok),1))*1e4:+.0f}bp")

    # ---- 分信号日明细（近20日）----
    if len(b_ok):
        dd = b_ok.groupby("sig").agg(base_bp=("base_ret", lambda s: s.mean() * 1e4),
                                     t_bp=("t_enh_bp", "mean"))
        dd["total_bp"] = dd["base_bp"] + dd["t_bp"]
        dd = dd.round(1)
        print("\n分信号日明细(最近20个, bp):")
        print(dd.tail(20).to_string())

        # ---- 最赚/最亏的T票 ----
        if not t.empty:
            by_code = t.groupby("code")["net"].agg(["sum", "count"]).sort_values("sum")
            print("\n做T最亏5只票:")
            print(by_code.head(5).to_string())
            print("做T最赚5只票:")
            print(by_code.tail(5).sort_values("sum", ascending=False).to_string())

    if args.out and not t.empty:
        t.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"\nT腿成交明细 → {args.out}")
    print(f"\n耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
