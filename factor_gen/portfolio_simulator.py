#!/usr/bin/env python3
"""100 万台账级持仓模拟器：回放生产预测 CSV 的每日 top-K 选股。

模式：
- --mode ndays（默认）：N 仓轮动。信号日 T 收盘出预测，T+1 开盘买入，持有 N 个交易日后
  开盘卖出（N=1 → T+2 开盘卖），与生产 --future-days N 口径对齐。
- --mode week：自然周周期。按交易日历的 ISO 日历周分段，每段首日（通常周一，遇节假日顺延
  为节后首个交易日）开盘买入上一交易日信号 top-K；段末（通常周五，遇节假日提前为节前
  最后交易日）收盘价全部清仓。跨节长假会把相邻周切成独立短周期，节前自动清仓规避
  节日隔夜风险。
- --mode timing：个股择时退出。每笔持仓独立应用 止损/止盈/移动止损/LLT/RSRS，
  触发即提前卖；未触发则持有至 max_hold 个交易日到期开盘卖出。

台账（round-trip，每笔完整交易一行，输出 CSV）：
  预测时间(signal_date) / 预测分数
  买入时间 / 买入价 / 手数 / 股数 / 买入金额 / 买入费用
  卖出时间 / 卖出价 / 卖出金额 / 卖出费用
  持有交易日 / 净盈亏(元) / 净收益率(%) / 备注
week 模式额外输出每周期的汇总行（周期标签/信号日/买入日/卖出日/手数/金额/费用/盈亏）。

A 股真实约束：100 股整手、佣金万3(最低5元) + 过户费万0.1(双边)、印花税万5(仅卖出)；
停牌：买入日停牌跳过该票；卖出日停牌顺延至复牌首日开盘卖出。

用法：
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode ndays --holding-days 1,2,3,5
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode week --top 5
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --max-hold 2 --stop-pct 0.05 --take-pct 0.08
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --timing-sweep
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --exit-rule llt --max-hold 3
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --exit-rule rsrs --max-hold 3
  python3 factor_gen/portfolio_simulator.py --universe csi300 --mode timing --exit-rule pct --take-pct 0.05 --index-filter ma20
"""
from __future__ import annotations

import os
import sys
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = _SCRIPT_DIR
for _up in range(5):
    if os.path.isdir(os.path.join(_BASE_DIR, "factor_gen")):
        break
    _p = os.path.dirname(_BASE_DIR)
    if _p == _BASE_DIR:
        break
    _BASE_DIR = _p

COMMISSION = 3e-4        # 佣金 万分之三
MIN_COMMISSION = 5.0     # 最低佣金 5 元
TRANSFER = 1e-5          # 过户费 万分之零点一（双边，简化为沪深都收）
STAMP = 5e-4             # 印花税 万分之五（仅卖出）
LOT = 100                # 一手 100 股

TRADE_COLS = [
    "trade_id", "period", "slot", "code", "name", "signal_date", "predict_score",
    "buy_date", "buy_price", "lots", "shares", "buy_amount", "buy_fee",
    "sell_date", "sell_price", "sell_amount", "sell_fee", "hold_days",
    "net_pnl", "ret_pct", "note",
]

# 台账 CSV 中文表头（仅写出时重命名，内部逻辑仍用英文 key）
TRADE_COLS_CN = {
    "trade_id": "交易编号", "period": "周期", "slot": "仓位",
    "code": "股票代码", "name": "股票名称",
    "signal_date": "信号日期", "predict_score": "预测分数",
    "buy_date": "买入日期", "buy_price": "买入价格", "lots": "手数",
    "shares": "股数", "buy_amount": "买入金额", "buy_fee": "买入费用",
    "sell_date": "卖出日期", "sell_price": "卖出价格",
    "sell_amount": "卖出金额", "sell_fee": "卖出费用",
    "hold_days": "持有交易日", "net_pnl": "净盈亏",
    "ret_pct": "净收益率(%)", "note": "备注",
}


# ----------------- QuantsPlaybook 研报择时方法（LLT / RSRS / 指数门控） -----------------

def cal_LLT(price: np.ndarray, alpha: float) -> np.ndarray:
    """低延迟趋势线 LLT（广发《低延迟趋势线与交易择时》）。

    二阶 IIR 滤波器，延迟显著低于同阶均线；alpha = 2/(d+1) 由 d 个交易日确定。
    """
    LLT = np.full(len(price), np.nan)
    if len(price) < 3:
        return LLT
    p = np.asarray(price, dtype=float)
    LLT[0], LLT[1] = p[0], p[1]
    a = alpha
    for i in range(2, len(p)):
        LLT[i] = ((a - a * a / 4) * p[i]
                  + (a * a / 2) * p[i - 1]
                  - (a - 3 * a * a / 4) * p[i - 2]
                  + 2 * (1 - a) * LLT[i - 1]
                  - (1 - a) ** 2 * LLT[i - 2])
    return LLT


def calc_llt_turn_series(close_p: pd.DataFrame, d: int) -> pd.DataFrame:
    """个股 LLT 拐头标记（1=向上, -1=向下, 0=数据不足），用截至当日的收盘价（无未来函数）。"""
    alpha = 2.0 / (d + 1)
    out = {}
    for code in close_p.columns:
        p = close_p[code].ffill().values
        n = len(p)
        turn = np.zeros(n, dtype=float)
        if n > d + 2:
            llt = cal_LLT(p, alpha)
            diff = np.diff(llt)
            turn[1:] = np.where(diff > 0, 1.0, np.where(diff < 0, -1.0, 0.0))
            turn[:d + 1] = 0.0
        out[code] = turn
    return pd.DataFrame(out, index=close_p.index)


def calc_rsrs_series(high_p: pd.DataFrame, low_p: pd.DataFrame, window: int = 18,
                     zscore_window: int = 240) -> pd.DataFrame:
    """RSRS（光大《基于阻力支撑相对强度 RSRS 的市场时机选择》/中金 QRS）：
    high = alpha + beta * low 滚动回归 beta 的时序 zscore。
    zscore 显著为负 → 支撑失守/趋势转弱。均用截至当日数据（无未来函数）。
    """
    codes = high_p.columns
    beta_all = pd.DataFrame(index=high_p.index, columns=codes, dtype=float)
    h_arr = high_p.values.astype(float)
    l_arr = low_p.values.astype(float)
    for j, code in enumerate(codes):
        h = h_arr[:, j]
        l = l_arr[:, j]
        beta = np.full(len(h), np.nan)
        for i in range(window - 1, len(h)):
            hh = h[i - window + 1:i + 1]
            ll = l[i - window + 1:i + 1]
            if np.isnan(hh).any() or np.isnan(ll).any():
                continue
            var_l = np.var(ll)
            if var_l == 0:
                continue
            beta[i] = np.cov(ll, hh, bias=True)[0, 1] / var_l
        beta_all[code] = beta
    roll = beta_all.rolling(zscore_window, min_periods=60)
    return (beta_all - roll.mean()) / roll.std()


def index_ma_gate(universe: str, n: int = 20) -> dict:
    """指数均线门控（趋势过滤）：指数收盘 >= MA(n) 允许新开仓，否则 gate=False。"""
    csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    idx = pd.read_csv(csv, encoding="utf-8-sig")
    col = "trade_date" if "trade_date" in idx.columns else idx.columns[0]
    idx[col] = idx[col].astype(str)
    idx = idx.sort_values(col)
    ma = idx["close"].rolling(n).mean()
    gate = pd.Series((idx["close"] >= ma).values, index=idx[col].values)
    return gate.to_dict()


def buy_fee(amount: float) -> float:
    return max(amount * COMMISSION, MIN_COMMISSION) + amount * TRANSFER


def sell_fee(amount: float) -> float:
    return max(amount * COMMISSION, MIN_COMMISSION) + amount * TRANSFER + amount * STAMP


def load_price_panel(universe: str):
    """读取股票日行情，返回开/高/低/收透视板（高/低供个股择时盘中触发判断）。"""
    csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_stock_daily.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(csv)
    px = pd.read_csv(csv, usecols=["代码", "时间", "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)"],
                     encoding="utf-8-sig", low_memory=False)
    px.columns = ["code", "dt", "open", "high", "low", "close"]
    open_p = px.pivot(index="dt", columns="code", values="open").sort_index()
    high_p = px.pivot(index="dt", columns="code", values="high").sort_index()
    low_p = px.pivot(index="dt", columns="code", values="low").sort_index()
    close_p = px.pivot(index="dt", columns="code", values="close").sort_index()
    return open_p, high_p, low_p, close_p


def load_daily_picks(universe: str, model: str, top: int):
    """读取预测 CSV，按日取 predicted_future_return 前 top。"""
    csv = os.path.join(_BASE_DIR, "data", "predict", f"predict_{universe}_{model}.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(csv)
    df = pd.read_csv(csv, encoding="utf-8-sig", low_memory=False)
    need = {"dt", "代码", "predicted_future_return"}
    if not need.issubset(df.columns):
        raise ValueError(f"预测 CSV 缺列: {need - set(df.columns)}")
    if "股票名称" not in df.columns:
        df["股票名称"] = ""
    df = df[["dt", "代码", "股票名称", "predicted_future_return"]].dropna(
        subset=["predicted_future_return"])
    picks = {}
    for dt, g in df.groupby("dt"):
        g = g.sort_values("predicted_future_return", ascending=False).head(top)
        picks[str(dt)] = list(zip(g["代码"].astype(str),
                                  g["股票名称"].astype(str),
                                  g["predicted_future_return"]))
    return picks


def _close_position(pos: dict, dt: str, day_i: int, price: float, stats: dict, done: list):
    """按给定价格平仓：回填卖出字段并计算净盈亏，移入已完成台账。"""
    amount = pos["shares"] * float(price)
    fee = sell_fee(amount)
    cost = pos["buy_amount"] + pos["buy_fee"]
    net = (amount - fee) - cost
    pos.update(
        sell_date=dt, sell_price=round(float(price), 4),
        sell_amount=round(amount, 2), sell_fee=round(fee, 2),
        hold_days=day_i - pos["buy_idx"],
        net_pnl=round(net, 2),
        ret_pct=round(net / cost * 100, 3) if cost > 0 else 0.0,
    )
    done.append(pos)
    stats["total_sell_amount"] += amount
    stats["total_fee"] += fee


def _finalize(open_positions: list, done: list, close_ff: pd.DataFrame, last_dt: str,
              last_i: int, stats: dict):
    """期末仍未平仓的持仓：按最后收盘价估值记账（note 标注，不计入卖出统计）。"""
    for pos in open_positions:
        c = close_ff.at[last_dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
        if pd.isna(c):
            c, note = 0.0, "期末停牌未平仓"
        else:
            note = "期末持仓(收盘估值)"
        amount = pos["shares"] * float(c)
        cost = pos["buy_amount"] + pos["buy_fee"]
        pos.update(
            sell_date=last_dt, sell_price=round(float(c), 4),
            sell_amount=round(amount, 2), sell_fee=0.0,
            hold_days=last_i - pos["buy_idx"],
            net_pnl=round((amount - cost), 2),
            ret_pct=round((amount - cost) / cost * 100, 3) if cost > 0 else 0.0,
            note=note,
        )
        done.append(pos)


def _metrics(eq: pd.DataFrame, stats: dict, **extra) -> dict:
    nav = eq["nav"]
    ret = nav.pct_change().dropna()
    n_days = len(eq)
    total_ret = nav.iloc[-1] - 1
    annual = nav.iloc[-1] ** (252 / max(n_days, 1)) - 1
    dd = (nav / nav.cummax() - 1).min()
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if len(ret) > 1 and ret.std() > 0 else 0.0
    closed = stats.get("closed_trades", 0)
    wins = stats.get("win_trades", 0)
    summary = dict(
        start=eq["dt"].iloc[0], end=eq["dt"].iloc[-1], days=n_days,
        final_nav=float(nav.iloc[-1]), total_return=total_ret,
        annualized=annual, max_drawdown=float(dd), sharpe=sharpe,
        buy_orders=stats["buy_orders"], skipped_lots=stats["skipped_lots"],
        skipped_signal=stats["skipped_busy"], delayed_sells=stats["delayed_sells"],
        total_buy_amount=stats["total_buy_amount"],
        total_sell_amount=stats["total_sell_amount"],
        total_fee=stats["total_fee"],
        win_rate=(wins / closed if closed else None),
        closed_trades=closed,
    )
    summary.update(extra)
    return summary


def _write_outputs(out_dir: str, universe: str, tag: str, trades_done: list,
                   eq: pd.DataFrame, period_rows: list | None = None):
    os.makedirs(out_dir, exist_ok=True)
    trades_df = pd.DataFrame(trades_done, columns=TRADE_COLS)
    trades_df = trades_df.rename(columns=TRADE_COLS_CN)
    trades_df.to_csv(os.path.join(out_dir, f"portfolio_sim_{universe}_{tag}_trades.csv"),
                     index=False, encoding="utf-8-sig")
    eq.to_csv(os.path.join(out_dir, f"portfolio_sim_{universe}_{tag}_equity.csv"),
              index=False, encoding="utf-8-sig")
    if period_rows is not None:
        pd.DataFrame(period_rows).to_csv(
            os.path.join(out_dir, f"portfolio_sim_{universe}_{tag}_periods.csv"),
            index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------- ndays 模式

def simulate_ndays(open_p: pd.DataFrame, close_p: pd.DataFrame, picks: dict,
                   holding_days: int, capital: float, top: int, out_dir: str,
                   universe: str, model: str):
    """N 仓轮动：持有 N 个交易日后开盘卖出。返回汇总指标 dict。"""
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    n_slots = holding_days
    slot_cash = [capital / n_slots for _ in range(n_slots)]
    positions: list[dict] = []   # 持仓（round-trip 记录）
    done: list[dict] = []        # 已平仓台账
    equity_rows = []
    sig_counter = 0
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, delayed_sells=0,
                 total_buy_amount=0.0, total_sell_amount=0.0, total_fee=0.0,
                 closed_trades=0, win_trades=0)

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        # ---- 1) 开盘：卖出到期持仓（顺延：停牌则 sell_idx+1）----
        for pos in list(positions):
            if pos["sell_idx"] > day_i:
                continue
            price = open_p.at[dt, pos["code"]] if pos["code"] in open_p.columns else np.nan
            if pd.isna(price):
                pos["sell_idx"] += 1
                stats["delayed_sells"] += 1
                continue
            _close_position(pos, dt, day_i, price, stats, done)
            slot_cash[pos["slot"]] += pos["sell_amount"] - pos["sell_fee"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘：执行昨日信号的买入（slot 轮转）----
        sig_dt = cal[day_i - 1] if day_i >= 1 else None
        if sig_dt in picks:
            slot = sig_counter % n_slots
            sig_counter += 1
            if any(p["slot"] == slot for p in positions) or slot_cash[slot] < LOT * 10:
                stats["skipped_busy"] += 1
            else:
                remaining = len(picks[sig_dt])
                for code, name, score in picks[sig_dt]:
                    price = open_p.at[dt, code] if code in open_p.columns else np.nan
                    if pd.isna(price):
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    target_cash = slot_cash[slot] / max(remaining, 1)
                    shares = int(target_cash / float(price) / LOT) * LOT
                    if shares <= 0:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    amount = shares * float(price)
                    fee = buy_fee(amount)
                    if amount + fee > slot_cash[slot]:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    slot_cash[slot] -= amount + fee
                    trade_id += 1
                    positions.append(dict(
                        trade_id=trade_id, period="", slot=slot, code=code, name=name,
                        signal_date=sig_dt,
                        predict_score=round(float(score), 6),
                        buy_date=dt, buy_price=round(float(price), 4),
                        lots=shares // LOT, shares=shares,
                        buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                        buy_idx=day_i, sell_idx=day_i + holding_days,
                        sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                        hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                    ))
                    stats["buy_orders"] += 1
                    stats["total_buy_amount"] += amount
                    stats["total_fee"] += fee
                    remaining -= 1

        # ---- 3) 收盘：mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = sum(slot_cash) + mv
        equity_rows.append(dict(dt=dt, cash=round(sum(slot_cash), 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    eq = pd.DataFrame(equity_rows)
    _finalize(positions, done, close_ff, eq["dt"].iloc[-1],
              cal.index(eq["dt"].iloc[-1]), stats)
    _write_outputs(out_dir, universe, f"{holding_days}d", done, eq)
    return _metrics(eq, stats, holding_days=holding_days, top=top, capital=capital,
                    mode="ndays")


# ----------------------------------------------------------------- week 模式

def _week_periods(cal: list):
    """按 ISO 日历周把交易日索引分组。返回 (period_days, labels, first_of, last_of)。"""
    iso = pd.to_datetime(pd.Series(cal)).dt.isocalendar()
    keys = list(zip(iso["year"].astype(int), iso["week"].astype(int)))
    period_days: list[list[int]] = []
    labels: list[str] = []
    cur_key = None
    for i, k in enumerate(keys):
        if k != cur_key:
            period_days.append([])
            labels.append(f"{k[0]}-W{k[1]:02d}")
            cur_key = k
        period_days[-1].append(i)
    first_of = {days[0]: p for p, days in enumerate(period_days)}
    last_of = {days[-1]: p for p, days in enumerate(period_days)}
    period_of = {i: p for p, days in enumerate(period_days) for i in days}
    return period_days, labels, first_of, last_of, period_of


def simulate_week(open_p: pd.DataFrame, close_p: pd.DataFrame, picks: dict,
                  capital: float, top: int, out_dir: str, universe: str, model: str):
    """自然周周期：段首开盘买入 T-1 信号，段末收盘全平；停牌顺延复牌首日开盘卖。"""
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    period_days, labels, first_of, last_of, period_of = _week_periods(cal)

    cash = capital
    positions: list[dict] = []
    done: list[dict] = []
    equity_rows = []
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, delayed_sells=0,
                 total_buy_amount=0.0, total_sell_amount=0.0, total_fee=0.0,
                 closed_trades=0, win_trades=0)
    # 周期聚合（按买入周期归属）
    pstat = defaultdict(lambda: dict(signal_date="", first_day="", last_day="",
                                     buy_orders=0, lots=0, buy_amount=0.0, sell_amount=0.0,
                                     fee=0.0, net_pnl=0.0, open_trades=0))

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        pno = period_of[day_i]
        ps = pstat[pno]
        ps["first_day"] = ps["first_day"] or dt
        ps["last_day"] = dt

        # ---- 1) 开盘：卖出上一周期末停牌顺延的持仓 ----
        for pos in list(positions):
            if not pos.get("pending_sell"):
                continue
            price = open_p.at[dt, pos["code"]] if pos["code"] in open_p.columns else np.nan
            if pd.isna(price):
                stats["delayed_sells"] += 1
                continue
            _close_position(pos, dt, day_i, price, stats, done)
            cash += pos["sell_amount"] - pos["sell_fee"]
            ps["sell_amount"] += pos["sell_amount"]
            ps["fee"] += pos["sell_fee"]
            ps["net_pnl"] += pos["net_pnl"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘：周期首日买入上一交易日信号 top-K（用当前可用现金等分）----
        if day_i in first_of and day_i >= 1:
            sig_dt = cal[day_i - 1]
            ps["signal_date"] = sig_dt
            if sig_dt in picks:
                remaining = len(picks[sig_dt])
                for code, name, score in picks[sig_dt]:
                    price = open_p.at[dt, code] if code in open_p.columns else np.nan
                    if pd.isna(price):
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    target_cash = cash / max(remaining, 1)
                    shares = int(target_cash / float(price) / LOT) * LOT
                    if shares <= 0:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    amount = shares * float(price)
                    fee = buy_fee(amount)
                    if amount + fee > cash:
                        stats["skipped_lots"] += 1
                        remaining -= 1
                        continue
                    cash -= amount + fee
                    trade_id += 1
                    positions.append(dict(
                        trade_id=trade_id, period=labels[pno], slot="", code=code, name=name,
                        signal_date=sig_dt,
                        predict_score=round(float(score), 6),
                        buy_date=dt, buy_price=round(float(price), 4),
                        lots=shares // LOT, shares=shares,
                        buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                        buy_idx=day_i, sell_idx=-1,
                        sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                        hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                        pending_sell=False,
                    ))
                    stats["buy_orders"] += 1
                    stats["total_buy_amount"] += amount
                    stats["total_fee"] += fee
                    ps["buy_orders"] += 1
                    ps["lots"] += shares // LOT
                    ps["buy_amount"] += amount
                    ps["fee"] += fee
                    remaining -= 1

        # ---- 3) 收盘：周期末日全平（收盘价）；停牌 → 标记顺延 ----
        if day_i in last_of:
            for pos in list(positions):
                price = close_p.at[dt, pos["code"]] if pos["code"] in close_p.columns else np.nan
                if pd.isna(price):
                    pos["pending_sell"] = True   # 顺延至复牌首日开盘卖出
                    stats["delayed_sells"] += 1
                    continue
                _close_position(pos, dt, day_i, price, stats, done)
                cash += pos["sell_amount"] - pos["sell_fee"]
                pstat[period_of[pos["buy_idx"]]]["sell_amount"] += pos["sell_amount"]
                pstat[period_of[pos["buy_idx"]]]["fee"] += pos["sell_fee"]
                pstat[period_of[pos["buy_idx"]]]["net_pnl"] += pos["net_pnl"]
                stats["closed_trades"] += 1
                if pos["net_pnl"] > 0:
                    stats["win_trades"] += 1
                positions.remove(pos)

        # ---- 4) mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = cash + mv
        equity_rows.append(dict(dt=dt, cash=round(cash, 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    eq = pd.DataFrame(equity_rows)
    _finalize(positions, done, close_ff, eq["dt"].iloc[-1],
              cal.index(eq["dt"].iloc[-1]), stats)

    period_rows = []
    for pno in sorted(pstat):
        ps = pstat[pno]
        period_rows.append(dict(
            period=labels[pno], signal_date=ps["signal_date"],
            first_day=ps["first_day"], last_day=ps["last_day"],
            buy_orders=ps["buy_orders"], lots=ps["lots"],
            buy_amount=round(ps["buy_amount"], 2), sell_amount=round(ps["sell_amount"], 2),
            fee=round(ps["fee"], 2), net_pnl=round(ps["net_pnl"], 2),
            ret_pct=round(ps["net_pnl"] / ps["buy_amount"] * 100, 3) if ps["buy_amount"] > 0 else 0.0,
        ))
    _write_outputs(out_dir, universe, "week", done, eq, period_rows)
    n_full = len([p for p in period_rows if p["buy_orders"] > 0])
    return _metrics(eq, stats, top=top, capital=capital, mode="week",
                    n_periods=len(period_rows), n_traded_periods=n_full)


# --------------------------------------------------------------- timing 模式

def simulate_timing(open_p: pd.DataFrame, high_p: pd.DataFrame, low_p: pd.DataFrame,
                    close_p: pd.DataFrame, picks: dict, stop_pct: float, take_pct: float,
                    trail_pct: float, max_hold: int, capital: float, top: int,
                    out_dir: str, universe: str, model: str, tag: str | None = None,
                    write_trades: bool = True, exit_rule: str = "pct",
                    llt_turn: pd.DataFrame | None = None,
                    rsrs_z: pd.DataFrame | None = None, rsrs_th: float = -1.0,
                    gate: dict | None = None):
    """个股择时退出：每笔持仓独立应用 止损/止盈/移动止损，触发即提前卖；
    未触发则持有至 max_hold 个交易日到期开盘卖出（1/2/3/5 = 单笔最长持有期封顶，
    而非组合横截面统一轮动）。

    日线触发口径（与分钟级回测一致）：
      - 跳空破线（开盘已过线）→ 开盘价成交；盘中触及 → 线价成交。
      - 同日止损/止盈均可触发时，保守按止损处理（日线无法分辨盘中先后）。
      - A股 T+1：买入当日不检查退出，规则自次日起生效。
      - 移动止损峰值 = max(买入价, 持有期内每日最高价)，触发日不更新峰值。
      - 卖出日停牌顺延至复牌首日按当日规则处理。

    研报退出规则（exit_rule，可与百分比规则叠加，优先级在百分比规则之后）：
      - llt：前一日 LLT（低延迟趋势线，广发）拐头向下 → 当日开盘卖出。
      - rsrs：前一日 RSRS beta zscore（光大/中金）跌破阈值 → 当日开盘卖出。
      - pct：仅百分比止盈/止损/移动止损。

    指数门控（gate）：信号日指数收盘 < MA(n) 时，次日不开新仓（只影响买入，不影响退出）。

    资金管理：每日信号用当前可用现金等分买入未持仓的 top-K（复利滚动）。
    """
    cal = list(open_p.index)
    cal_idx = {d: i for i, d in enumerate(cal)}
    start_i = cal_idx.get(min(picks), 0) if picks else 0
    close_ff = close_p.ffill()
    cash = capital
    positions: list[dict] = []
    done: list[dict] = []
    equity_rows = []
    trade_id = 0
    stats = dict(buy_orders=0, skipped_lots=0, skipped_busy=0, delayed_sells=0,
                 total_buy_amount=0.0, total_sell_amount=0.0, total_fee=0.0,
                 closed_trades=0, win_trades=0)
    exits: dict[str, int] = defaultdict(int)

    def _px(panel: pd.DataFrame, dt: str, code: str) -> float:
        return panel.at[dt, code] if code in panel.columns else np.nan

    for day_i, dt in enumerate(cal[start_i:], start=start_i):
        # ---- 1) 持仓退出检查（T+1：买入当日跳过）----
        for pos in list(positions):
            if day_i == pos["buy_idx"]:
                continue
            code = pos["code"]
            o = _px(open_p, dt, code)
            h = _px(high_p, dt, code)
            l = _px(low_p, dt, code)
            if pd.isna(o):
                stats["delayed_sells"] += 1
                continue
            if day_i - pos["buy_idx"] >= max_hold:
                price, reason = float(o), "到期"
            else:
                price, reason = None, ""
                # 固定止损（先判，保守：同日双触发按止损）
                if stop_pct > 0:
                    line = pos["buy_price"] * (1 - stop_pct)
                    if o <= line:
                        price, reason = float(o), "跳空止损"
                    elif not pd.isna(l) and l <= line:
                        price, reason = float(line), "止损"
                # 固定止盈
                if price is None and take_pct > 0:
                    line = pos["buy_price"] * (1 + take_pct)
                    if o >= line:
                        price, reason = float(o), "跳空止盈"
                    elif not pd.isna(h) and h >= line:
                        price, reason = float(line), "止盈"
                # 移动止损（峰值=买入价与持有期各日最高价的最大值）
                if price is None and trail_pct > 0:
                    peak = max(pos.get("peak", pos["buy_price"]), pos["buy_price"])
                    line = peak * (1 - trail_pct)
                    if o <= line:
                        price, reason = float(o), "跳空移动止损"
                    elif not pd.isna(l) and l <= line:
                        price, reason = float(line), "移动止损"
                # LLT 拐头退出（前一日 LLT 向下拐头 → 今日开盘卖出）
                if price is None and exit_rule == "llt" and llt_turn is not None and day_i >= 1:
                    t = llt_turn.at[cal[day_i - 1], code] if code in llt_turn.columns else np.nan
                    if not pd.isna(t) and t < 0:
                        price, reason = float(o), "LLT拐头"
                # RSRS 弱势退出（前一日 beta zscore 跌破阈值 → 今日开盘卖出）
                if price is None and exit_rule == "rsrs" and rsrs_z is not None and day_i >= 1:
                    z = rsrs_z.at[cal[day_i - 1], code] if code in rsrs_z.columns else np.nan
                    if not pd.isna(z) and z < rsrs_th:
                        price, reason = float(o), "RSRS弱势"
                if price is None:
                    if trail_pct > 0 and not pd.isna(h):
                        pos["peak"] = max(pos.get("peak", pos["buy_price"]), float(h))
                    continue
            _close_position(pos, dt, day_i, price, stats, done)
            pos["note"] = reason
            exits[reason] += 1
            cash += pos["sell_amount"] - pos["sell_fee"]
            stats["closed_trades"] += 1
            if pos["net_pnl"] > 0:
                stats["win_trades"] += 1
            positions.remove(pos)

        # ---- 2) 开盘：执行昨日信号买入（现金等分，跳过已持仓/停牌）----
        sig_dt = cal[day_i - 1] if day_i >= 1 else None
        if gate is not None and sig_dt is not None and not gate.get(str(sig_dt)[:10], True):
            stats["skipped_busy"] += 1   # 指数门控：信号日收于均线下方，禁止新开仓
            sig_dt = None
        if sig_dt in picks:
            held = {p["code"] for p in positions}
            cand = [(c, n, s) for c, n, s in picks[sig_dt] if c not in held]
            remaining = len(cand)
            for code, name, score in cand:
                price = _px(open_p, dt, code)
                if pd.isna(price):
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                target_cash = cash / max(remaining, 1)
                shares = int(target_cash / float(price) / LOT) * LOT
                if shares <= 0:
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                amount = shares * float(price)
                fee = buy_fee(amount)
                if amount + fee > cash:
                    stats["skipped_lots"] += 1
                    remaining -= 1
                    continue
                cash -= amount + fee
                trade_id += 1
                positions.append(dict(
                    trade_id=trade_id, period="", slot="", code=code, name=name,
                    signal_date=sig_dt,
                    predict_score=round(float(score), 6),
                    buy_date=dt, buy_price=round(float(price), 4),
                    lots=shares // LOT, shares=shares,
                    buy_amount=round(amount, 2), buy_fee=round(fee, 2),
                    buy_idx=day_i, sell_idx=-1, peak=round(float(price), 4),
                    sell_date="", sell_price=np.nan, sell_amount=0.0, sell_fee=0.0,
                    hold_days=0, net_pnl=0.0, ret_pct=0.0, note="",
                ))
                stats["buy_orders"] += 1
                stats["total_buy_amount"] += amount
                stats["total_fee"] += fee
                remaining -= 1

        # ---- 3) mark-to-market ----
        mv = 0.0
        for pos in positions:
            c = close_ff.at[dt, pos["code"]] if pos["code"] in close_ff.columns else np.nan
            mv += pos["shares"] * (0.0 if pd.isna(c) else float(c))
        equity = cash + mv
        equity_rows.append(dict(dt=dt, cash=round(cash, 2),
                                market_value=round(mv, 2),
                                equity=round(equity, 2), nav=round(equity / capital, 6)))

    eq = pd.DataFrame(equity_rows)
    _finalize(positions, done, close_ff, eq["dt"].iloc[-1],
              cal.index(eq["dt"].iloc[-1]), stats)
    tag = tag or f"timing_h{max_hold}_s{round(stop_pct*100)}_t{round(take_pct*100)}_r{round(trail_pct*100)}"
    if write_trades:
        _write_outputs(out_dir, universe, tag, done, eq)
    summary = _metrics(eq, stats, mode="timing", max_hold=max_hold,
                       stop_pct=stop_pct, take_pct=take_pct, trail_pct=trail_pct,
                       top=top, capital=capital, exit_rule=exit_rule)
    summary["exits"] = dict(exits)
    summary["tag"] = tag
    return summary


def index_benchmark(universe: str, start: str, end: str):
    """同期指数收益基准。"""
    csv = os.path.join(_BASE_DIR, "data", f"{universe}_jq", f"{universe}_jq_index_daily.csv")
    if not os.path.exists(csv):
        return None
    idx = pd.read_csv(csv, encoding="utf-8-sig")
    col = "trade_date" if "trade_date" in idx.columns else idx.columns[0]
    idx[col] = idx[col].astype(str)
    idx = idx[(idx[col] >= start) & (idx[col] <= end)].sort_values(col)
    if len(idx) < 2 or "close" not in idx.columns:
        return None
    return float(idx["close"].iloc[-1] / idx["close"].iloc[0] - 1)


def _print_summary_row(label: str, s: dict):
    win = f"{s['win_rate']*100:.1f}%" if s.get("win_rate") is not None else "-"
    print(f"{label:>14} {s['final_nav']:>8.4f} {s['total_return']*100:>8.2f} "
          f"{s['annualized']*100:>7.2f} {s['max_drawdown']*100:>7.2f} {s['sharpe']:>5.2f} "
          f"{s['total_fee']:>9.0f} {s['buy_orders']:>6} {win:>6}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="100 万台账级持仓模拟器（回放生产预测选股）")
    ap.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi1000"])
    ap.add_argument("--model", default="linear", help="预测 CSV 后缀: predict_<u>_<model>.csv")
    ap.add_argument("--mode", default="ndays", choices=["ndays", "week", "timing"],
                    help="ndays=N日轮动（默认）; week=自然周周期（周一买/周五或节前收盘清仓）; "
                         "timing=个股择时退出（止损/止盈/移动止损 + 最长持有期封顶）")
    ap.add_argument("--holding-days", default="1,2,3,5",
                    help="（ndays 模式）逗号分隔的持仓交易日数")
    ap.add_argument("--stop-pct", type=float, default=0.0,
                    help="（timing 模式）个股固定止损比例，如 0.03；0=不启用")
    ap.add_argument("--take-pct", type=float, default=0.0,
                    help="（timing 模式）个股固定止盈比例，如 0.05；0=不启用")
    ap.add_argument("--trail-pct", type=float, default=0.0,
                    help="（timing 模式）移动止损回撤比例（自持有期最高价），如 0.03；0=不启用")
    ap.add_argument("--max-hold", type=int, default=2,
                    help="（timing 模式）单笔最长持有交易日，到期开盘卖出")
    ap.add_argument("--timing-sweep", action="store_true",
                    help="（timing 模式）扫描 max_hold{1,2,3,5}×止损{0,3%,5%}×止盈{0,5%,8%} 网格")
    ap.add_argument("--exit-rule", default="pct", choices=["pct", "llt", "rsrs"],
                    help="（timing 模式）研报退出规则: pct=百分比止盈止损(默认); "
                         "llt=低延迟趋势线拐头退出(广发); rsrs=阻力支撑相对强度弱势退出(光大/中金)")
    ap.add_argument("--llt-d", type=int, default=10,
                    help="（exit-rule llt）LLT 趋势线日数 d，alpha=2/(d+1)，默认 10")
    ap.add_argument("--rsrs-window", type=int, default=18,
                    help="（exit-rule rsrs）回归窗口 N，默认 18")
    ap.add_argument("--rsrs-zwin", type=int, default=240,
                    help="（exit-rule rsrs）zscore 窗口 M，默认 240")
    ap.add_argument("--rsrs-th", type=float, default=-1.0,
                    help="（exit-rule rsrs）zscore 卖出阈值，低于即退出，默认 -1.0")
    ap.add_argument("--index-filter", default="none", choices=["none", "ma20", "ma60"],
                    help="（timing 模式）指数均线门控: 信号日指数收盘低于 MA(n) 则当日不开新仓")
    ap.add_argument("--capital", type=float, default=1_000_000.0, help="总资金（元），默认 100 万")
    ap.add_argument("--top", type=int, default=5, help="每日买入前 K 只")
    ap.add_argument("--start-date", default=None, help="回放起始信号日（含），默认全部")
    ap.add_argument("--end-date", default=None, help="回放结束信号日（含），默认全部")
    ap.add_argument("--out-dir", default=None, help="输出目录，默认 data/sim")
    ap.add_argument("--print-periods", action="store_true",
                    help="（week 模式）控制台打印每周期的买卖明细摘要")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(_BASE_DIR, "data", "sim")
    print(f"加载行情面板 ({args.universe}) ...", flush=True)
    open_p, high_p, low_p, close_p = load_price_panel(args.universe)
    print(f"加载预测选股: data/predict/predict_{args.universe}_{args.model}.csv ...", flush=True)
    picks = load_daily_picks(args.universe, args.model, args.top)
    if args.start_date:
        picks = {d: v for d, v in picks.items() if d >= args.start_date}
    if args.end_date:
        picks = {d: v for d, v in picks.items() if d <= args.end_date}
    if not picks:
        print("无有效信号日。")
        return
    print(f"信号日 {len(picks)} 天: {min(picks)} ~ {max(picks)}", flush=True)

    summaries = []
    if args.mode == "timing":
        if args.timing_sweep:
            print("\n=== 个股择时网格扫描: max_hold{1,2,3,5} × 止损{0,3%,5%} × 止盈{0,5%,8%} ===",
                  flush=True)
            print(f"{'参数':>14} {'期末净值':>8} {'总收益%':>8} {'年化%':>7} {'回撤%':>7} "
                  f"{'夏普':>5} {'费用(元)':>9} {'买笔数':>6} {'胜率':>6}", flush=True)
            rows = []
            for mh in (1, 2, 3, 5):
                for sp in (0.0, 0.03, 0.05):
                    for tp in (0.0, 0.05, 0.08):
                        s = simulate_timing(open_p, high_p, low_p, close_p, picks,
                                            sp, tp, args.trail_pct, mh,
                                            args.capital, args.top, out_dir,
                                            args.universe, args.model,
                                            write_trades=False)
                        rows.append(s)
                        _print_summary_row(
                            f"h{mh}s{round(sp*100)}t{round(tp*100)}", s)
            flat = []
            for s in rows:
                d = {k: v for k, v in s.items() if k != "exits"}
                d["exit_breakdown"] = "; ".join(f"{k}x{v}" for k, v in s["exits"].items())
                flat.append(d)
            os.makedirs(out_dir, exist_ok=True)
            pd.DataFrame(flat).to_csv(
                os.path.join(out_dir, f"portfolio_sim_{args.universe}_timing_sweep.csv"),
                index=False, encoding="utf-8-sig")
            print(f"\n网格汇总已写入 {out_dir}/portfolio_sim_{args.universe}_timing_sweep.csv",
                  flush=True)
        else:
            llt_turn = rsrs_z = gate = None
            if args.exit_rule == "llt":
                print(f"计算 LLT 拐头序列 (d={args.llt_d}) ...", flush=True)
                llt_turn = calc_llt_turn_series(close_p, args.llt_d)
            if args.exit_rule == "rsrs":
                print(f"计算 RSRS 序列 (N={args.rsrs_window}, M={args.rsrs_zwin}) ...",
                      flush=True)
                rsrs_z = calc_rsrs_series(high_p, low_p, args.rsrs_window, args.rsrs_zwin)
            if args.index_filter != "none":
                n_ma = int(args.index_filter[2:])
                print(f"计算指数 MA{n_ma} 门控 ...", flush=True)
                gate = index_ma_gate(args.universe, n_ma)
            print(f"\n=== 模拟 个股择时（退出规则 {args.exit_rule} / 最长持有 {args.max_hold} 日 / 止损 "
                  f"{args.stop_pct or '无'} / 止盈 {args.take_pct or '无'} / "
                  f"移动止损 {args.trail_pct or '无'} / 指数门控 {args.index_filter}）===",
                  flush=True)
            tag = (f"timing_{args.exit_rule}_h{args.max_hold}"
                   f"_s{round(args.stop_pct*100)}t{round(args.take_pct*100)}"
                   f"r{round(args.trail_pct*100)}")
            if args.index_filter != "none":
                tag += f"_{args.index_filter}"
            s = simulate_timing(open_p, high_p, low_p, close_p, picks,
                                args.stop_pct, args.take_pct, args.trail_pct,
                                args.max_hold, args.capital, args.top,
                                out_dir, args.universe, args.model, tag=tag,
                                exit_rule=args.exit_rule, llt_turn=llt_turn,
                                rsrs_z=rsrs_z, rsrs_th=args.rsrs_th, gate=gate)
            summaries.append(s)
    elif args.mode == "ndays":
        for n in [int(x) for x in str(args.holding_days).split(",") if x.strip()]:
            print(f"\n=== 模拟 N={n} 仓 / 持有 {n} 日 ===", flush=True)
            s = simulate_ndays(open_p, close_p, picks, n, args.capital, args.top,
                               out_dir, args.universe, args.model)
            summaries.append(s)
    else:
        print("\n=== 模拟 自然周周期（周一开盘买 / 周五或节前收盘卖）===", flush=True)
        s = simulate_week(open_p, close_p, picks, args.capital, args.top,
                          out_dir, args.universe, args.model)
        summaries.append(s)
        if args.print_periods:
            print("\n---- 周期明细 ----", flush=True)
            rows = pd.read_csv(os.path.join(out_dir, f"portfolio_sim_{args.universe}_week_periods.csv"),
                               encoding="utf-8-sig")
            for _, p in rows.iterrows():
                print(f"  周期 {p['period']} | 预测 {p['signal_date'] or '-':>10} | "
                      f"买 {p['first_day']} 卖 {p['last_day']} | "
                      f"{int(p['buy_orders'])} 笔/{int(p['lots'])} 手 | "
                      f"买 {p['buy_amount']:>9.0f} 卖 {p['sell_amount']:>9.0f} | "
                      f"费 {p['fee']:>6.0f} | 净 {p['net_pnl']:>+8.0f} ({p['ret_pct']:+.2f}%)",
                      flush=True)

    bench = index_benchmark(args.universe, min(picks), max(picks))
    print(f"\n==== 对照表（资金 {args.capital:.0f} 元，top{args.top}） ====", flush=True)
    print(f"{'模式':>14} {'期末净值':>8} {'总收益%':>8} {'年化%':>7} {'回撤%':>7} "
          f"{'夏普':>5} {'费用(元)':>9} {'买笔数':>6} {'胜率':>6}", flush=True)
    for s in summaries:
        if s["mode"] == "timing":
            label = (f"{s.get('exit_rule', 'pct')}-h{s['max_hold']}"
                     f"s{round(s['stop_pct']*100)}t{round(s['take_pct']*100)}")
        elif s["mode"] == "week":
            label = "week"
        else:
            label = str(s["holding_days"])
        _print_summary_row(label, s)
    for s in summaries:
        print(f"[{s['mode']}{s.get('holding_days', '')}] 买入 {s['buy_orders']} 笔 | "
              f"弃单 {s['skipped_lots']} | 弃信号 {s['skipped_signal']} | 顺延卖出 {s['delayed_sells']} | "
              f"已平仓 {s['closed_trades']} 笔 | 总费用 {s['total_fee']:.0f} 元", flush=True)
        if s["mode"] == "timing" and s.get("exits"):
            print("    退出原因:", " | ".join(f"{k} {v} 笔" for k, v in s["exits"].items()),
                  flush=True)
    if bench is not None:
        print(f"同期 {args.universe} 指数收益: {bench*100:.2f}%", flush=True)
    print(f"\n台账（逐笔: 预测/买入/卖出时间·手数·金额·费用·净盈亏）已写入 {out_dir}/", flush=True)


if __name__ == "__main__":
    main()