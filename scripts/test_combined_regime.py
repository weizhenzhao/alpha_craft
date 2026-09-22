#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双 regime 组合模拟：门控开→短持+止盈；门控关→长持+做T（资金级现金模拟）
================================================================================
规则（10万本金, 每只2万, 最多5只）:
  Regime A (信号日门控=开, 强市):
    T+1 开盘买入 top5 → 最多持有 2 个交易日, 到期次日开盘卖出;
    盘中冲高 +5% 即止盈(触及按 +5% 成交, 开盘已高于止盈价按开盘成交; 买入当日T+1不可卖)
  Regime B (信号日门控=关, 弱市):
    T+1 开盘买入 top5 → 持有 5 个交易日, 末日收盘卖出(无止盈);
    持有期内 门控(前一日)=关 的日子对 振幅≥4% 的持仓做T(先卖后买, 2万/腿)
费用: 佣金万3(最低5)+印花税万5(卖)+过户费。现金约束: 钱不够就少买。
用法: python3 scripts/test_combined_regime.py [--capital 100000] [--no-tp-check-open]
"""
import argparse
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
TP = 0.05          # Regime A 止盈幅度
HOLD_A = 2         # Regime A 最大持有交易日数
PER_STOCK = 20000  # 每只投入


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=100000)
    ap.add_argument("--min-amp", type=float, default=0.04)
    ap.add_argument("--hold-b", type=int, default=5, help="Regime B 持有交易日数(默认5)")
    ap.add_argument("--no-b", action="store_true",
                    help="门控关不开新仓(空仓持币); 仅对残留持仓做T")
    ap.add_argument("--out", default="", help="交易流水CSV")
    args = ap.parse_args()
    t0 = time.time()

    base.MIN_DIR = MIN_DIR
    base.DAY_CSV = os.path.join(ROOT, "data", "csi300_jq", "csi300_jq_stock_daily.csv")

    # ---- 日历 / 信号 / 门控 ----
    cal = sorted(f[:-4] for f in os.listdir(MIN_DIR)
                 if re.fullmatch(r"\d{4}-\d{2}-\d{2}", f[:-4]))
    picks_map = load_picks(PRED_CSV)
    from factor_gen.qmt_trader import _vote2_gate
    gate = _vote2_gate()
    sig_days = sorted(gate.keys())
    prev_gate = {}  # 持有日 → 前一交易日门控(做T判定, 无未来函数)
    for i, d in enumerate(cal):
        j = None
        try:
            j = sig_days.index(d)
            prev_gate[d] = gate[sig_days[j - 1]] if j > 0 else True
        except ValueError:
            prev_gate[d] = None
    n_a = sum(1 for d in cal[1:] if d in picks_map and gate.get(d, None) is True)
    n_b = sum(1 for d in cal[1:] if d in picks_map and gate.get(d, None) is False)
    print(f"日历 {len(cal)} 天 | 信号日: 门控开 {n_a} / 关 {n_b}")

    # ---- 行情透视表 (day → code → open/high/close) ----
    d = pd.read_csv(base.DAY_CSV, encoding="utf-8-sig",
                    usecols=["代码", "dt", "开盘价(元)", "最高价(元)", "收盘价(元)"])
    d["dt"] = d["dt"].astype(str).str[:10]
    O = d.pivot(index="dt", columns="代码", values="开盘价(元)").sort_index()
    H = d.pivot(index="dt", columns="代码", values="最高价(元)").sort_index()
    C = d.pivot(index="dt", columns="代码", values="收盘价(元)").sort_index()

    # ---- 做T用日频上下文 (ATR/昨收/振幅) ----
    all_days = base.load_days()
    daily = {pd.Timestamp(dt).strftime("%Y-%m-%d"): g.set_index("code")
             for dt, g in all_days.groupby("date")}

    # ---- 资金模拟 ----
    cash = args.capital
    positions = []   # {code, shares, entry, i0, regime, regime_sig}
    ledger = []      # 流水
    stats = dict(a_buy=0, b_buy=0, a_tp=0, a_exp=0, b_exp=0, t_trades=0,
                 a_pnl=0.0, b_pnl=0.0, t_pnl=0.0)

    def sell(pos, px, day, reason):
        nonlocal cash
        amt = px * pos["shares"]
        fee = base.fee_sell(amt)
        cash += amt - fee
        pnl = amt - fee - pos["cost"]
        stats["a_pnl" if pos["regime"] == "A" else "b_pnl"] += pnl
        stats["a_tp" if reason == "TP" else ("a_exp" if pos["regime"] == "A" else "b_exp")] += 1
        ledger.append(dict(day=day, code=pos["code"], act="卖出", px=round(px, 3),
                           shares=pos["shares"], pnl=round(pnl, 2), fee=round(fee, 2),
                           regime=pos["regime"], reason=reason))
        pos["alive"] = False

    for i, day in enumerate(cal):
        if day not in O.index:
            continue
        o_row, h_row, c_row = O.loc[day], H.loc[day], C.loc[day]

        # 1) 到期卖出(开盘): A 持满2天, B 在末日收盘卖(先记着, 盘末处理)
        for pos in positions:
            if not pos.get("alive", True):
                continue
            age = i - pos["i0"]
            if pos["regime"] == "A" and age >= HOLD_A:
                px = o_row.get(pos["code"], np.nan)
                if np.isfinite(px):
                    sell(pos, float(px), day, "到期")
        positions = [p for p in positions if p.get("alive", True)]

        # 2) 开盘买入(现金够才买): 信号 = 前一交易日, regime 由信号日门控决定
        #    --no-b: 门控关 → 空仓持币, 不开新仓(残留持仓照常管理)
        if i > 0:
            sig = cal[i - 1]
            picks = picks_map.get(sig)
            g = gate.get(sig)
            if picks and g is not None and not (args.no_b and not g):
                regime = "A" if g else "B"
                for code in picks:
                    if cash < PER_STOCK:
                        break
                    px = o_row.get(code, np.nan)
                    if not np.isfinite(px) or px <= 0:
                        continue
                    sh = int(PER_STOCK / px / 100) * 100
                    if sh <= 0:
                        continue
                    fee = base.fee_buy(px * sh)
                    cash -= px * sh + fee
                    stats["a_buy" if regime == "A" else "b_buy"] += 1
                    positions.append(dict(code=code, shares=sh, entry=float(px), i0=i,
                                          cost=px * sh + fee, regime=regime, alive=True))

        # 3) 盘中止盈(仅A, 买入当日不可卖): 触及 entry*1.05 按该价成交; 开盘已过线按开盘
        for pos in positions:
            if not pos.get("alive", True) or pos["regime"] != "A":
                continue
            if i - pos["i0"] < 1:
                continue
            hi = h_row.get(pos["code"], np.nan)
            op = o_row.get(pos["code"], np.nan)
            if not (np.isfinite(hi) and np.isfinite(op)):
                continue
            tp_px = pos["entry"] * (1 + TP)
            if hi >= tp_px:
                sell(pos, float(max(op, tp_px)), day, "TP")
        positions = [p for p in positions if p.get("alive", True)]

        # 4) 弱市做T: 门控(前一日)=关 时, 对 B 持仓跑做T内核
        if prev_gate.get(day) is False:
            held_b = {p["code"] for p in positions
                      if p["regime"] == "B" and p.get("alive", True)}
            if held_b:
                gctx = daily.get(day)
                if gctx is not None:
                    sub = gctx[gctx.index.isin(held_b)]
                    if args.min_amp > 0:
                        sub = sub[sub["amp_y"] >= args.min_amp]
                    if not sub.empty:
                        trs = base.backtest_day(f"{day}.csv", sub,
                                                k_sell=0.5, k_buy=0.2, amt=PER_STOCK)  # 扫描定稿: 样本外验证胜率70%
                        for tr in trs:
                            cash += tr["net"]
                            stats["t_pnl"] += tr["net"]
                            stats["t_trades"] += 1
                            ledger.append(dict(day=day, code=tr["code"], act="做T",
                                               px=round(tr["sell"], 3), shares=tr["shares"],
                                               pnl=round(tr["net"], 2), fee=round(tr["fee"], 2),
                                               regime="T", reason=tr["reason"]))

        # 5) B 到期收盘卖出
        for pos in positions:
            if not pos.get("alive", True) or pos["regime"] != "B":
                continue
            if i - pos["i0"] >= args.hold_b:
                px = c_row.get(pos["code"], np.nan)
                if np.isfinite(px):
                    sell(pos, float(px), day, "到期")
        positions = [p for p in positions if p.get("alive", True)]

    # 期末清仓(按最后收盘)
    if positions:
        last = cal[-1]
        c_row = C.loc[last] if last in C.index else None
        for pos in positions:
            px = float(c_row.get(pos["code"], np.nan)) if c_row is not None else np.nan
            if np.isfinite(px):
                sell(pos, px, last, "期末清仓")
        positions = [p for p in positions if p.get("alive", True)]

    # ---- 汇总 ----
    total = cash - args.capital
    print()
    print("=" * 66)
    print(f"双regime组合模拟 [{cal[0]} ~ {cal[-1]}]  本金 {args.capital:,.0f} 元")
    print("=" * 66)
    print(f"期末资产    : {cash:,.0f} 元   总盈亏 {total:+,.0f} 元 ({total/args.capital*100:+.2f}%)")
    print(f"Regime A(门控开): 买 {stats['a_buy']} 只 | 止盈 {stats['a_tp']} / 到期 {stats['a_exp']} | 盈亏 {stats['a_pnl']:+,.0f}")
    print(f"Regime B(门控关): 买 {stats['b_buy']} 只 | 到期 {stats['b_exp']} | 盈亏 {stats['b_pnl']:+,.0f}")
    print(f"做T(弱市)      : {stats['t_trades']} 笔 | 盈亏 {stats['t_pnl']:+,.0f}")
    # 月度盈亏
    L = pd.DataFrame(ledger)
    if not L.empty:
        L["month"] = L["day"].str[:7]
        m = L.groupby("month")["pnl"].sum().round(0)
        held_days = len(cal)
        print(f"\n月度盈亏(元):")
        print(m.to_string())
        print(f"\n资金利用率≈满仓天数: 见上; 共 {held_days} 个交易日")
    if args.out:
        L.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"流水 → {args.out}")
    print(f"耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
