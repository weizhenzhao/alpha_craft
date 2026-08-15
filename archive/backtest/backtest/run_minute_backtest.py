#!/usr/bin/env python3
"""
Backtrader 分钟级回测：factor_predict 选股 × T+1 卖点规则。

与 data_daily/link_predict_first_peak_return.py 使用相同卖点逻辑；
仅对 predict 中实际选中的标的加载分钟线（约 top-K / 天），按笔跑 Cerebro。

用法:
  python backtest/run_minute_backtest.py
  python backtest/run_minute_backtest.py --predict data/predict_linear.csv --start 2025-01-01 --end 2025-06-01
  python backtest/run_minute_backtest.py --validate   # 与 link 脚本逐笔对比
  python backtest/run_minute_backtest.py --cash 1000000 --top 5
  python backtest/run_minute_backtest.py --slippage-bps 5 --commission 0.0003
  python backtest/run_minute_backtest.py --no-costs   # 仅毛收益，与 link 一致
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import backtrader as bt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_daily"))

from backtest.minute_data import load_minute_day, minute_to_bt_feed, stock_minute_bars
from backtest.minute_peak_strategy import MinutePeakStrategy
from backtest.trade_costs import TradeCostConfig, net_trade_return
from jq_common import JQ_TRADE_DAYS_CSV  # noqa: E402
from link_predict_first_peak_return import (  # noqa: E402
    DEFAULT_DAILY_CSV,
    DEFAULT_MINUTE_DIR,
    DEFAULT_PREDICT,
    ifind_to_jq,
    infer_top_k,
    load_daily_close_subset,
    load_trade_days,
    minute_day_close,
    next_trade_day_map,
    print_strategy_report,
    resolve_sell_row,
)


def resolve_buy_close(
    dt_str: str,
    jq_code: str,
    *,
    minute_dir: Path,
    minute_cache: dict[str, pd.DataFrame],
    buy_close_daily: float | None,
    minute_close_by_day: dict[str, pd.Series],
) -> float | None:
    mc = minute_close_by_day.get(dt_str)
    if mc is not None and jq_code in mc.index:
        v = float(mc[jq_code])
        if v > 0:
            return v
    if buy_close_daily is not None and buy_close_daily > 0:
        return float(buy_close_daily)
    return None


def run_one_trade(
    bars: pd.DataFrame,
    *,
    buy_close: float,
    before_time: str,
    open_stop_pct: float,
    cash_alloc: float,
) -> MinutePeakStrategy | None:
    if bars.empty or buy_close <= 0:
        return None
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(minute_to_bt_feed(bars))
    cerebro.addstrategy(
        MinutePeakStrategy,
        buy_close=buy_close,
        before_time=before_time,
        open_stop_pct=open_stop_pct,
        cash_alloc=cash_alloc,
    )
    strats = cerebro.run()
    return strats[0] if strats else None


def link_reference_row(
    bars: pd.DataFrame,
    buy_close: float,
    *,
    before_time: str,
    open_stop_pct: float,
) -> dict | None:
    peak = resolve_sell_row(
        bars.rename(columns={"datetime": "datetime"}),
        before_time,
        buy_close=buy_close,
        open_stop_pct=open_stop_pct,
    )
    if not peak:
        return None
    ret = peak["sell_high"] / buy_close - 1
    return {"sell_type": peak.get("sell_type"), "return_pct": ret, "sell_high": peak["sell_high"]}


def run_backtest(args) -> pd.DataFrame:
    predict_path = Path(args.predict)
    minute_dir = Path(args.minute_dir)
    pred = pd.read_csv(predict_path, encoding="utf-8-sig")
    pred["dt"] = pd.to_datetime(pred["dt"])
    pred["代码"] = pred["代码"].astype(str)
    pred["jq_code"] = pred["代码"].map(ifind_to_jq)
    pred["dt_str"] = pred["dt"].dt.strftime("%Y-%m-%d")

    if args.start:
        pred = pred[pred["dt"] >= pd.Timestamp(args.start)]
    if args.end:
        pred = pred[pred["dt"] <= pd.Timestamp(args.end)]

    trade_days = load_trade_days()
    print(
        f"交易日历来源: jq ({JQ_TRADE_DAYS_CSV.name})，共 {len(trade_days)} 天",
        flush=True,
    )
    nxt_map = next_trade_day_map(trade_days)
    pred["sell_date"] = pred["dt_str"].map(nxt_map)

    available = {p.stem for p in minute_dir.glob("*.csv")}
    work = pred[pred["sell_date"].isin(available)].copy()
    print(f"预测行: {len(pred)}，T+1 有分钟数据: {len(work)}")

    daily_close = load_daily_close_subset(
        Path(args.daily_csv),
        work[["dt_str", "代码"]].rename(columns={"dt_str": "dt"}),
    )
    if not daily_close.empty:
        daily_close["dt"] = pd.to_datetime(daily_close["dt"])
        work = work.merge(
            daily_close.rename(columns={"buy_close": "buy_close_daily"}),
            left_on=["dt", "代码"],
            right_on=["dt", "代码"],
            how="left",
        )
    else:
        work["buy_close_daily"] = np.nan

    minute_cache: dict[str, pd.DataFrame] = {}
    minute_close_by_day: dict[str, pd.Series] = {}
    for d in sorted(work["dt_str"].unique()):
        minute_close_by_day[d] = minute_day_close(minute_dir, minute_cache, d)

    top_k = args.top or infer_top_k(work)
    cash_per = args.cash / top_k if top_k > 0 else args.cash

    rows: list[dict] = []
    validate_diffs = []

    for sell_date, grp in work.groupby("sell_date", sort=True):
        if sell_date not in minute_cache:
            path = minute_dir / f"{sell_date}.csv"
            minute_cache[sell_date] = load_minute_day(path) if path.exists() else pd.DataFrame()
        day_df = minute_cache[sell_date]

        for _, r in grp.iterrows():
            buy_close = resolve_buy_close(
                r["dt_str"],
                r["jq_code"],
                minute_dir=minute_dir,
                minute_cache=minute_cache,
                buy_close_daily=r.get("buy_close_daily"),
                minute_close_by_day=minute_close_by_day,
            )
            bars = stock_minute_bars(day_df, r["jq_code"], before_time=args.before)
            if bars.empty:
                bars = pd.DataFrame()

            strat = (
                run_one_trade(
                    bars,
                    buy_close=buy_close or 0,
                    before_time=args.before,
                    open_stop_pct=args.open_stop_pct,
                    cash_alloc=cash_per,
                )
                if buy_close and buy_close > 0
                else None
            )

            bt_ret = strat.return_pct if strat is not None else np.nan
            bt_type = strat.sell_type if strat is not None else np.nan
            sell_px_raw = strat.sell_price if strat is not None else np.nan

            cost_detail = None
            if (
                not args.no_costs
                and buy_close
                and buy_close > 0
                and strat is not None
                and strat.sell_price is not None
            ):
                cost_detail = net_trade_return(
                    buy_close,
                    strat.sell_price,
                    cash_per,
                    args.cost_cfg,
                )

            bt_ret_net = cost_detail["bt_return_net"] if cost_detail else bt_ret

            ref = (
                link_reference_row(
                    bars,
                    buy_close,
                    before_time=args.before,
                    open_stop_pct=args.open_stop_pct,
                )
                if buy_close and buy_close > 0 and not bars.empty
                else None
            )
            ref_ret = ref["return_pct"] if ref else np.nan
            ref_type = ref["sell_type"] if ref else np.nan

            if args.validate and ref is not None and strat is not None:
                if ref_type != bt_type or not np.isclose(ref_ret, bt_ret, rtol=0, atol=1e-9):
                    validate_diffs.append(
                        (r["dt_str"], r["代码"], ref_type, bt_type, ref_ret, bt_ret)
                    )

            rows.append(
                {
                    "dt": r["dt_str"],
                    "sell_date": sell_date,
                    "代码": r["代码"],
                    "股票名称": r.get("股票名称"),
                    "jq_code": r["jq_code"],
                    "predicted_future_return": r.get("predicted_future_return"),
                    "buy_close": buy_close,
                    "sell_price_raw": sell_px_raw,
                    "buy_exec": cost_detail["buy_exec"] if cost_detail else np.nan,
                    "sell_exec": cost_detail["sell_exec"] if cost_detail else np.nan,
                    "shares": cost_detail["shares"] if cost_detail else np.nan,
                    "total_fees": cost_detail["total_fees"] if cost_detail else np.nan,
                    "sell_type": bt_type,
                    "bt_return": bt_ret,
                    "bt_return_net": bt_ret_net,
                    "link_return": ref_ret,
                    "link_sell_type": ref_type,
                }
            )

    out = pd.DataFrame(rows)
    out["first_peak_return"] = out["bt_return_net"] if not args.no_costs else out["bt_return"]

    if args.validate:
        if validate_diffs:
            print(f"\n[validate] 与 link 脚本不一致: {len(validate_diffs)} 笔")
            for item in validate_diffs[:10]:
                print(f"  {item}")
        else:
            matched = out["link_return"].notna().sum()
            print(f"\n[validate] 全部一致 ({matched} 笔有效)")

    return out, top_k


def simulate_portfolio_equity(
    trades: pd.DataFrame,
    *,
    initial_cash: float,
    return_col: str = "bt_return_net",
) -> pd.Series:
    """等权 top-K：每日组合收益 → 资金曲线（return_col 已含滑点/费用）。"""
    valid = trades[trades[return_col].notna()].copy()
    if valid.empty:
        return pd.Series(dtype=float)
    valid["dt"] = pd.to_datetime(valid["dt"])
    daily_ret = valid.groupby("dt")[return_col].mean()
    equity = initial_cash * (1 + daily_ret).cumprod()
    equity.index = pd.to_datetime(equity.index)
    return equity


def _cost_cfg_from_args(args) -> TradeCostConfig:
    return TradeCostConfig(
        commission=args.commission,
        transfer_fee=args.transfer_fee,
        stamp_tax=args.stamp_tax,
        slippage_bps=args.slippage_bps,
        lot_size=args.lot_size,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtrader 分钟卖点回测")
    parser.add_argument("--predict", default=str(DEFAULT_PREDICT))
    parser.add_argument("--minute-dir", default=str(DEFAULT_MINUTE_DIR))
    parser.add_argument("--daily-csv", default=str(DEFAULT_DAILY_CSV))
    parser.add_argument("--before", default="10:30")
    parser.add_argument("--open-stop-pct", type=float, default=3.0)
    parser.add_argument("--cash", type=float, default=1_000_000.0, help="总资金")
    parser.add_argument("--top", type=int, default=0, help="每天持仓数（0=从 predict 推断）")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--validate", action="store_true", help="与 link 脚本逐笔对比（毛收益）")
    parser.add_argument("--no-costs", action="store_true", help="不扣滑点/费用，与 link 一致")
    parser.add_argument("--commission", type=float, default=0.0003, help="佣金率，默认万3")
    parser.add_argument("--transfer-fee", type=float, default=0.00001, help="过户费率")
    parser.add_argument("--stamp-tax", type=float, default=0.0005, help="印花税率（仅卖）")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="买卖滑点 bps，买加价/卖减价")
    parser.add_argument("--lot-size", type=int, default=100, help="A股整手")
    parser.add_argument("-o", "--out", default=str(ROOT / "backtest" / "minute_backtest_trades.csv"))
    args = parser.parse_args()
    args.cost_cfg = _cost_cfg_from_args(args)

    print("=" * 60)
    print("Backtrader 分钟级回测（方案三）")
    print("=" * 60)
    if args.no_costs:
        print("  费用: 关闭（毛收益）")
    else:
        c = args.cost_cfg
        print(
            f"  费用: 佣金={c.commission:.4%} 过户={c.transfer_fee:.4%} "
            f"印花税={c.stamp_tax:.4%} 滑点={c.slippage_bps}bps 整手={c.lot_size}"
        )

    trades, top_k = run_backtest(args)
    if trades.empty:
        print("无有效交易")
        return 1

    ret_col = "bt_return_net" if not args.no_costs else "bt_return"
    valid = trades[ret_col].notna()
    print(f"\n有效笔数: {valid.sum()} / {len(trades)}")
    if valid.any():
        s = trades.loc[valid, ret_col]
        print(f"单笔{'净' if not args.no_costs else ''}收益均值: {s.mean():.4%}, 中位数: {s.median():.4%}")
        if not args.no_costs and trades["bt_return"].notna().any():
            g = trades.loc[trades["bt_return"].notna(), "bt_return"]
            print(f"单笔毛收益均值: {g.mean():.4%}（对比）")
            if trades["total_fees"].notna().any():
                avg_fee = trades.loc[valid, "total_fees"].mean()
                print(f"单笔平均费用: {avg_fee:,.2f} 元（等权资金 {args.cash / top_k:,.0f}/只）")
        print(f"\n--- {'净' if not args.no_costs else ''}收益策略报告 ---")
        print_strategy_report(
            trades,
            "first_peak_return",
            top_k,
            exclude_last_day=False,
            apply_turnover_cost=args.no_costs,
        )

    equity = simulate_portfolio_equity(trades, initial_cash=args.cash, return_col=ret_col)
    if not equity.empty:
        total = equity.iloc[-1] / args.cash - 1
        print(f"\n组合资金曲线: 初始 {args.cash:,.0f} → 期末 {equity.iloc[-1]:,.0f} ({total:.2%})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n交易明细: {out_path}")

    eq_path = out_path.with_name("minute_backtest_equity.csv")
    equity.to_csv(eq_path, header=["equity"], encoding="utf-8-sig")
    print(f"资金曲线: {eq_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
