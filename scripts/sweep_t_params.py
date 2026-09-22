#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
做T参数网格扫描（在 T 实际上场的环境里调参: top5池 × 弱市日 × 振幅≥4%）
================================================================================
复用 test_intraday_picks 的持仓口径（top5 持有5天）与 test_intraday_csi800 的做T规则,
对 k_sell × k_buy × stop_atr 网格扫描, 按净盈亏排序。

性能关键: 每个交易日的分钟文件只解析一次, 且只保留当日持仓票的行
(300只×240bar → 5只×240bar), 之后 48 个参数组合全部复用内存数据。
做T规则与 backtest_day 完全一致(信号看当分钟收盘, 下一分钟开盘成交)。

用法:
  python3 scripts/sweep_t_params.py                       # 弱市日(默认)
  python3 scripts/sweep_t_params.py --all-days            # 所有持有日(对照)
"""
import argparse
import itertools
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import test_intraday_csi800 as base  # noqa: E402
from test_intraday_picks import load_picks  # noqa: E402

MIN_DIR = "/Volumes/Elements/宽聚数据/minute_csi300"
PRED_CSV = os.path.join(ROOT, "data", "predict", "predict_csi300_linear.csv")


def fast_t(day: str, g: pd.DataFrame, atr: float, pc: float,
           k_sell: float, k_buy: float, stop_atr, amt: int,
           up_lim=0.095, dn_lim=-0.095, eps=0.001) -> list:
    """单票单日做T（规则与 base.backtest_day 内循环逐行一致, 输入已预过滤提速）。"""
    n = len(g)
    if n < 20 or atr is None or np.isnan(atr) or not pc or pc <= 0:
        return []
    tp = (g["high"] + g["low"] + g["close"]) / 3
    cv = ((tp * g["volume"]).cumsum() / g["volume"].cumsum()).to_numpy()
    closes = g["close"].to_numpy()
    opens = g["open"].to_numpy()
    times = g["dt"].dt.time.to_numpy()
    sh = max(100, int(amt / (closes[0] * 1.02) / 100) * 100)
    t1430 = pd.Timestamp("14:30").time()
    t1455 = pd.Timestamp("14:55").time()
    trades = []
    pos, sell_px, sell_i, sell_sh = 0, 0.0, -1, 0
    for i in range(n - 1):
        c, nxt_o = closes[i], opens[i + 1]
        chg = c / pc - 1
        t = times[i]
        if pos == 0:
            if chg >= 0.05:
                continue
            if c >= cv[i] + k_sell * atr:
                if chg >= up_lim:
                    continue
                sell_px, sell_i, sell_sh = nxt_o, i + 1, sh
                pos = 1
        else:
            done, px = False, 0.0
            if stop_atr is not None and c >= sell_px + stop_atr * atr:
                px, done = nxt_o, True
            elif t >= t1430 and c <= sell_px * (1 + eps):
                px, done = nxt_o, True
            elif c <= cv[i] - k_buy * atr:
                if chg <= dn_lim:
                    continue
                px, done = nxt_o, True
            if done:
                gp = (sell_px - px) * sell_sh
                f = base.fee_sell(sell_px * sell_sh) + base.fee_buy(px * sell_sh)
                trades.append(round(gp - f, 2))
                pos = 0
    if pos == 1:
        i_end = int(np.where(times == t1455)[0][0]) if (times == t1455).any() else n - 1
        last_c = closes[i_end]
        gp = (sell_px - last_c) * sell_sh
        f = base.fee_sell(sell_px * sell_sh) + base.fee_buy(last_c * sell_sh)
        trades.append(round(gp - f, 2))
    return trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-days", type=int, default=5)
    ap.add_argument("--min-amp", type=float, default=0.04)
    ap.add_argument("--all-days", action="store_true", help="不过滤弱市日")
    ap.add_argument("--amt", type=int, default=20000)
    ap.add_argument("--start", default=None, help="只用该日期之后的任务(样本外检验)")
    ap.add_argument("--end", default=None, help="只用该日期之前的任务(训练段)")
    ap.add_argument("--grid", default="full", choices=["full", "top"],
                    help="full=48组合全网格; top=只测头部几组(k_sell 0.4/0.5 × k_buy 0.15/0.2)")
    args = ap.parse_args()
    t0 = time.time()

    base.MIN_DIR = MIN_DIR
    base.DAY_CSV = os.path.join(ROOT, "data", "csi300_jq", "csi300_jq_stock_daily.csv")

    # ---- 日历 / 信号 / 门控(前一日) ----
    cal = sorted(f[:-4] for f in os.listdir(MIN_DIR)
                 if re.fullmatch(r"\d{4}-\d{2}-\d{2}", f[:-4]))
    picks_map = load_picks(PRED_CSV)
    from factor_gen.qmt_trader import _vote2_gate
    gate = _vote2_gate()
    sig_days = sorted(gate.keys())
    prev_gate = {}
    for i, d in enumerate(cal):
        try:
            j = sig_days.index(d)
            prev_gate[d] = gate[sig_days[j - 1]] if j > 0 else True
        except ValueError:
            prev_gate[d] = None

    # ---- 持仓展开: 持有日 → set(代码) ----
    t_tasks = {}
    for sig, codes in sorted(picks_map.items()):
        try:
            j = cal.index(sig)
        except ValueError:
            continue
        for d in cal[j + 1: j + 1 + args.hold_days]:
            t_tasks.setdefault(d, set()).update(codes)

    # ---- 日频上下文 ----
    all_days = base.load_days()
    daily = {pd.Timestamp(dt).strftime("%Y-%m-%d"): g.set_index("code")
             for dt, g in all_days.groupby("date")}

    if args.all_days:
        run_days = [d for d in cal if t_tasks.get(d)]
    else:
        run_days = [d for d in cal if prev_gate.get(d) is False and t_tasks.get(d)]
    if args.start:
        run_days = [d for d in run_days if d >= args.start]
    if args.end:
        run_days = [d for d in run_days if d <= args.end]
    print(f"扫描环境: {'所有持有日' if args.all_days else '弱市日(前一日门控关)'} "
          f"{len(run_days)} 天, 持有{args.hold_days}日, 振幅>={args.min_amp:.0%}, {args.amt}元/腿")

    # ---- 预处理: 每天只解析一次分钟文件, 只留持仓票 ----
    pools = []  # [(day, code, minute_g, atr, pc)]
    for d in run_days:
        gctx = daily.get(d)
        if gctx is None:
            continue
        sub = gctx[gctx.index.isin(t_tasks[d])]
        if args.min_amp > 0:
            sub = sub[sub["amp_y"] >= args.min_amp]
        if sub.empty:
            continue
        m = pd.read_csv(os.path.join(MIN_DIR, f"{d}.csv"),
                        usecols=["code", "open", "high", "low", "close", "volume", "时间"])
        m = m[m["volume"] > 0].copy()
        m["dt"] = pd.to_datetime(m["时间"])
        for code, row in sub.iterrows():
            g = m[m["code"].str.startswith(code[:6] + ".") |
                  (m["code"] == code)].copy()  # 聚宽码前6位匹配通达信码
            if g.empty:
                continue
            g = g.sort_values("dt").reset_index(drop=True)
            pools.append((d, code, g, float(row["ATR"]), float(row["prev_close"])))
    print(f"数据预热完成: {len(pools)} 个 (日,票) 任务, 耗时 {time.time()-t0:.0f}s")

    # ---- 网格 ----
    grid = list(itertools.product(
        [0.2, 0.3, 0.4, 0.5],        # k_sell
        [0.05, 0.1, 0.15, 0.2],      # k_buy
        [None, 0.8, 1.5],            # stop_atr
    ))
    if args.grid == "top":
        grid = [(0.5, 0.2, None), (0.5, 0.15, None), (0.4, 0.2, None),
                (0.4, 0.15, None), (0.5, 0.1, None), (0.3, 0.1, None)]
    rows = []
    for k_sell, k_buy, stop in grid:
        nets = []
        for d, code, g, atr, pc in pools:
            nets.extend(fast_t(d, g, atr, pc, k_sell, k_buy, stop, args.amt))
        a = np.array(nets) if nets else np.array([0.0])
        rows.append(dict(k_sell=k_sell, k_buy=k_buy, stop=stop if stop else "-",
                         n=len(nets), net=round(float(a.sum()), 0),
                         wr=round(float((a > 0).mean() * 100), 1),
                         per=round(float(a.mean()), 1)))
    r = pd.DataFrame(rows).sort_values("net", ascending=False)
    print()
    print(f"做T参数网格（按净盈亏排序）:")
    print(r.to_string(index=False))
    print(f"\n总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
