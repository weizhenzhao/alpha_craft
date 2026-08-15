#!/usr/bin/env python3
"""
基于 factor_predict.py 的线性预测脚本；评估用收益口径（止盈/止损）：

  选股日 T 收盘买入，次日 T+1 按顺序判断：
    1. 最低价触及止损线 → 按止损比例卖出
    2. 否则最高价触及止盈线 → 按止盈比例卖出
    3. 否则 → 按 T+1 收盘价卖出

  默认 --bracket-mode hl：止盈=涨到近5日最高价，止损=跌到近5日最低价（每股每天不同）
  波动率模式：--bracket-mode vol；固定比例：--bracket-mode fixed

预测打分、选股逻辑与 factor_predict.py 完全一致。

用法:
  python3 factor_predict_next_high.py --top 5 --start-date 2025-01-01 --end-date 2025-12-31 \\
      --vol-lambda 0 --hl-bracket-window 5 --out data/predict_linear_next_high.csv
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

try:
    from factor_gen.factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        _compute_monthly_metrics,
        build_linear_predictor,
        compute_future_return_nd,
        load_alpha_names,
        load_factor_values,
        load_index_pct,
        load_index_residualize_betas,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        load_unbuyable_stocks,
        run_prediction_with_vol_lambda,
    )
    from factor_gen.index_data import index_data_path
    from factor_gen.stock_data import stock_data_path
    from factor_gen.industry_neutralize import get_industry_for_df
except ImportError:
    from factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        _compute_monthly_metrics,
        build_linear_predictor,
        compute_future_return_nd,
        load_alpha_names,
        load_factor_values,
        load_index_pct,
        load_index_residualize_betas,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        load_unbuyable_stocks,
        run_prediction_with_vol_lambda,
    )
    from index_data import index_data_path
    from stock_data import stock_data_path
    from industry_neutralize import get_industry_for_df

try:
    from factor_gen.stock_timing_vol import compute_vol_bracket_panel
except ImportError:
    from stock_timing_vol import compute_vol_bracket_panel


EXIT_TYPE_COL = '第二天卖出方式'
_EXIT_TYPE_LABEL = {'take_profit': '止盈', 'stop_loss': '止损', 'close': '收盘'}


def realized_ret_col(
    take_profit_pct: float,
    stop_loss_pct: float,
    *,
    dynamic_bracket: bool = False,
) -> str:
    if dynamic_bracket:
        return '第二天动态止盈止损卖出收益率'
    parts = []
    if take_profit_pct and take_profit_pct > 0:
        parts.append(f'止盈{int(round(take_profit_pct * 100))}%')
    if stop_loss_pct and stop_loss_pct > 0:
        parts.append(f'止损{int(round(stop_loss_pct * 100))}%')
    if parts:
        return f'第二天{"".join(parts)}卖出收益率'
    return '第二天最高价减前收收益率'


def use_bracket_exit(
    take_profit_pct: float,
    stop_loss_pct: float,
    *,
    dynamic_bracket: bool = False,
) -> bool:
    if dynamic_bracket:
        return True
    return (take_profit_pct and take_profit_pct > 0) or (stop_loss_pct and stop_loss_pct > 0)


def compute_highlow_bracket_panel(
    data_csv: str,
    *,
    window: int = 5,
) -> pd.DataFrame:
    """
    每股每个交易日：用近 window 日最高/最低价生成动态止盈/止损比例。

    止盈比例 = (近N日最高价 - T收盘) / T收盘
    止损比例 = (T收盘 - 近N日最低价) / T收盘
    """
    raw = _load_daily_ohlc(data_csv, with_low=True)
    g = raw.groupby('代码', sort=False)
    close_t = raw['收盘价(元)']
    min_periods = max(1, window)
    roll_high = g['最高价(元)'].transform(
        lambda x: x.rolling(window, min_periods=min_periods).max()
    )
    roll_low = g['最低价(元)'].transform(
        lambda x: x.rolling(window, min_periods=min_periods).min()
    )
    valid_close = close_t > 0
    take_profit_pct = ((roll_high - close_t) / close_t).where(valid_close, np.nan).clip(lower=0)
    stop_loss_pct = ((close_t - roll_low) / close_t).where(valid_close, np.nan).clip(lower=0)

    out = raw[['dt', '代码']].copy()
    out['near_high'] = roll_high.values
    out['near_low'] = roll_low.values
    out['take_profit_pct'] = take_profit_pct.values
    out['stop_loss_pct'] = stop_loss_pct.values
    out['代码'] = out['代码'].astype(str)
    return out


def _load_daily_ohlc(data_csv: str, *, with_low: bool = True) -> pd.DataFrame:
    if not os.path.exists(data_csv):
        raise FileNotFoundError(f"行情 CSV 不存在: {data_csv}")

    df = pd.read_csv(data_csv, encoding='utf-8-sig', low_memory=False)
    date_col = 'dt' if 'dt' in df.columns else '时间'
    if date_col not in df.columns or '代码' not in df.columns:
        raise ValueError(f"行情 CSV 需含 代码 与 {date_col}")

    cols = ['收盘价(元)', '最高价(元)']
    if with_low:
        cols.append('最低价(元)')
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"行情 CSV 缺少列: {missing}")

    raw = df[['代码', date_col] + cols].copy()
    raw = raw.rename(columns={date_col: 'dt'})
    raw['dt'] = pd.to_datetime(raw['dt'].astype(str).str[:10])
    for c in cols:
        raw[c] = pd.to_numeric(raw[c], errors='coerce')
    agg = {'收盘价(元)': 'last', '最高价(元)': 'max'}
    if with_low:
        agg['最低价(元)'] = 'min'
    raw = raw.groupby(['代码', 'dt'], as_index=False).agg(agg)
    return raw.sort_values(['代码', 'dt'])


def compute_next_day_high_vs_close_return(
    data_csv: str,
    max_gap_days: int = 3,
) -> pd.DataFrame:
    """收益 = (T+1 最高价 - T 收盘价) / T 收盘价（未启用止盈止损时）。"""
    raw = _load_daily_ohlc(data_csv, with_low=False)
    g = raw.groupby('代码', sort=False)
    close_t = raw['收盘价(元)']
    high_next = g['最高价(元)'].shift(-1)
    next_dt = g['dt'].shift(-1)
    gap_days = (next_dt - raw['dt']).dt.days
    invalid = gap_days.isna() | (gap_days > max_gap_days) | (close_t <= 0) | close_t.isna()
    ret = ((high_next - close_t) / close_t).where(~invalid)

    out = raw[['dt', '代码']].copy()
    out['future_return_nd'] = ret.values
    return out.dropna(subset=['future_return_nd'])


def _bracket_exit_from_ohlc(
    raw: pd.DataFrame,
    *,
    take_profit_pct: float | pd.Series | np.ndarray,
    stop_loss_pct: float | pd.Series | np.ndarray,
    max_gap_days: int = 3,
) -> pd.DataFrame:
    """按止盈/止损阈值（标量或逐行）计算次日 bracket 收益。"""
    g = raw.groupby('代码', sort=False)
    close_t = raw['收盘价(元)']
    high_next = g['最高价(元)'].shift(-1)
    low_next = g['最低价(元)'].shift(-1)
    close_next = g['收盘价(元)'].shift(-1)
    next_dt = g['dt'].shift(-1)
    gap_days = (next_dt - raw['dt']).dt.days
    invalid = gap_days.isna() | (gap_days > max_gap_days) | (close_t <= 0) | close_t.isna()

    high_ret = (high_next - close_t) / close_t
    low_ret = (low_next - close_t) / close_t
    close_ret = (close_next - close_t) / close_t

    tp_arr = np.asarray(take_profit_pct, dtype=float)
    sl_arr = np.asarray(stop_loss_pct, dtype=float)
    inv = invalid.fillna(True).values

    use_sl = sl_arr > 0
    use_tp = tp_arr > 0
    hit_sl = (low_ret.values <= -sl_arr) & use_sl
    hit_tp = (high_ret.values >= tp_arr) & use_tp & ~hit_sl
    hit_sl = hit_sl & ~inv
    hit_tp = hit_tp & ~inv

    ret = np.where(hit_sl, -sl_arr, np.where(hit_tp, tp_arr, close_ret.values))
    exit_type = np.where(hit_sl, 'stop_loss', np.where(hit_tp, 'take_profit', 'close'))

    out = raw[['dt', '代码']].copy()
    out['future_return_nd'] = pd.Series(ret, index=raw.index).where(~invalid).values
    out['exit_type'] = pd.Series(exit_type, index=raw.index).where(~invalid).values
    out['hit_take_profit'] = hit_tp
    out['hit_stop_loss'] = hit_sl
    if tp_arr.ndim > 0 and tp_arr.size == len(raw):
        out['take_profit_pct'] = tp_arr
        out['stop_loss_pct'] = sl_arr
        for c in ('vol', 'near_high', 'near_low'):
            if c in raw.columns:
                out[c] = raw[c].values
    return out.dropna(subset=['future_return_nd'])


def compute_next_day_bracket_exit_return(
    data_csv: str,
    take_profit_pct: float = 0.15,
    stop_loss_pct: float = 0.10,
    max_gap_days: int = 3,
    *,
    bracket_mode: str = 'hl',
    hl_bracket_window: int = 5,
    vol_bracket_window: int = 5,
    vol_bracket_k: float = 1.0,
) -> pd.DataFrame:
    """
    选股日 T 收盘买入，次日卖出（先判断止损，再判断止盈，否则收盘卖）：
      - 触及止损: 收益 = -stop_loss_pct（固定或该股当日动态值）
      - 否则触及止盈: 收益 = +take_profit_pct
      - 否则: 收益 = (T+1 收盘 - T 收盘) / T 收盘
    """
    raw = _load_daily_ohlc(data_csv, with_low=True)
    if bracket_mode in ('hl', 'vol'):
        if bracket_mode == 'hl':
            thresholds = compute_highlow_bracket_panel(
                data_csv, window=hl_bracket_window
            )
        else:
            thresholds = compute_vol_bracket_panel(
                data_csv, window=vol_bracket_window, k=vol_bracket_k
            )
        raw = raw.copy()
        raw['代码'] = raw['代码'].astype(str)
        raw = raw.merge(thresholds, on=['dt', '代码'], how='left')
        if bracket_mode == 'vol':
            raw['take_profit_pct'] = raw['take_profit_pct'].fillna(vol_bracket_k * 0.02)
            raw['stop_loss_pct'] = raw['stop_loss_pct'].fillna(vol_bracket_k * 0.02)
        else:
            raw['take_profit_pct'] = raw['take_profit_pct'].fillna(0.0)
            raw['stop_loss_pct'] = raw['stop_loss_pct'].fillna(0.0)
        return _bracket_exit_from_ohlc(
            raw,
            take_profit_pct=raw['take_profit_pct'].values,
            stop_loss_pct=raw['stop_loss_pct'].values,
            max_gap_days=max_gap_days,
        )
    return _bracket_exit_from_ohlc(
        raw,
        take_profit_pct=take_profit_pct,
        stop_loss_pct=stop_loss_pct,
        max_gap_days=max_gap_days,
    )


def merge_exit_meta_to_combined(
    combined_df: pd.DataFrame,
    bracket_df: pd.DataFrame,
) -> pd.DataFrame:
    """合并卖出方式等元数据到选股结果（收益列已由 ret_nd 写入 future_return）。"""
    meta_cols = ['dt', '代码', 'exit_type', 'hit_take_profit', 'hit_stop_loss']
    for c in ('take_profit_pct', 'stop_loss_pct', 'vol', 'near_high', 'near_low'):
        if c in bracket_df.columns:
            meta_cols.append(c)
    bracket_df = bracket_df.copy()
    bracket_df['代码'] = bracket_df['代码'].astype(str)
    combined_df = combined_df.copy()
    combined_df['代码'] = combined_df['代码'].astype(str)
    combined_df = combined_df.drop(columns=meta_cols[2:], errors='ignore')
    return combined_df.merge(bracket_df[meta_cols], on=['dt', '代码'], how='left')


def _print_strategy_stats(
    combined_df: pd.DataFrame,
    *,
    eval_col: str,
    eval_label: str,
    top_k: int,
    future_days: int,
) -> None:
    """打印策略统计与分月指标（eval_col 为个股实现收益列名）。"""
    if eval_col not in combined_df.columns:
        return

    daily_strategy_return = combined_df.groupby('dt')[eval_col].mean()
    if len(daily_strategy_return) > 1 and future_days >= 1:
        sorted_dates = sorted(daily_strategy_return.index)
        to_drop = (
            sorted_dates[-future_days:]
            if len(sorted_dates) >= future_days
            else [sorted_dates[-1]]
        )
        daily_strategy_return = daily_strategy_return.drop(to_drop, errors='ignore')
    daily_strategy_return = daily_strategy_return.dropna()
    if len(daily_strategy_return) < 2:
        return

    exclude_n = future_days
    print(f"  统计效果时已排除最后{exclude_n}天（未来{future_days}日收益未出）")
    print(f"  评估口径: {eval_label}")

    mean_daily_raw = float(daily_strategy_return.mean())
    if abs(mean_daily_raw) > 0.5:
        daily_strategy_return = daily_strategy_return / 100.0
    mean_daily = float(daily_strategy_return.mean())
    std_daily = float(daily_strategy_return.std())
    if std_daily <= 0:
        std_daily = 1e-10
    n_days = len(daily_strategy_return)
    total_return = float(daily_strategy_return.sum())
    sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0
    cum = daily_strategy_return.cumsum()
    peak = cum.cummax()
    dd = cum - peak
    max_dd = float((-dd).max()) if len(dd) else 0.0
    trough_date = dd.idxmin() if len(dd) and max_dd > 0 else None
    peak_date = None
    if trough_date is not None:
        before = cum.loc[:trough_date]
        if len(before) > 0:
            pv = before.max()
            peak_date = before[before == pv].index[-1]
    calmar = (
        (total_return / max_dd)
        if max_dd > 0
        else (total_return if total_return <= 0 else np.inf)
    )
    win_rate_daily = float((daily_strategy_return > 0).mean())
    valid_dates = set(daily_strategy_return.index)
    stock_returns = combined_df[combined_df['dt'].isin(valid_dates)][eval_col].dropna()
    win_rate_stock = float((stock_returns > 0).mean()) if len(stock_returns) > 0 else np.nan
    wins = stock_returns[stock_returns > 0]
    losses = stock_returns[stock_returns < 0]
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    profit_loss_ratio = (
        (avg_win / abs(avg_loss))
        if (avg_loss != 0 and len(losses) > 0)
        else (np.inf if len(wins) > 0 else np.nan)
    )
    print(
        f"策略日收益（{top_k} 只等权，未扣手续费）: {n_days} 个交易日, "
        f"日均 {mean_daily:.4%}, 日收益标准差 {std_daily:.4%}"
    )
    stock_wr_str = f"{win_rate_stock:.2%}" if np.isfinite(win_rate_stock) else "N/A"
    print(
        f"每天{top_k}只选股胜率: 日胜率 {win_rate_daily:.2%}"
        f"（{int((daily_strategy_return > 0).sum())}/{n_days} 天为正）, 个股胜率 {stock_wr_str}"
    )
    plr_str = (
        "∞"
        if (np.isinf(profit_loss_ratio) and profit_loss_ratio > 0)
        else (f"{profit_loss_ratio:.2f}" if np.isfinite(profit_loss_ratio) else "N/A")
    )
    loss_detail = (
        f"盈利股均 {avg_win:.4%} / 亏损股均 {abs(avg_loss):.4%}"
        if len(losses) > 0
        else f"盈利股均 {avg_win:.4%}，无亏损"
    )
    print(f"盈亏比: {plr_str} （{loss_detail}）")
    print(f"期间累计收益（未扣手续费）: {total_return:.4%}")
    print(f"夏普比率 (Sharpe, rf=0): {sharpe:.4f}")
    if trough_date is not None:
        print(
            f"最大回撤: {max_dd:.4%}  "
            f"（{pd.Timestamp(peak_date).date() if peak_date else '?'} 峰值 → "
            f"{pd.Timestamp(trough_date).date()} 谷底）"
        )
    else:
        print(f"最大回撤: {max_dd:.4%}")
    min_daily = float(daily_strategy_return.min())
    min_daily_date = daily_strategy_return.idxmin()
    print(f"单日组合最大跌幅: {min_daily:.4%}  （{pd.Timestamp(min_daily_date).date()}）")
    print(f"卡玛比率 (Calmar): {calmar:.4f}")

    if 'hit_take_profit' in combined_df.columns:
        sub = combined_df[combined_df['dt'].isin(valid_dates)]
        hit_tp = sub['hit_take_profit'].dropna()
        if len(hit_tp) > 0:
            print(f"触及止盈卖出占比: {hit_tp.mean():.2%}（{int(hit_tp.sum())}/{len(hit_tp)} 只）")
    if 'hit_stop_loss' in combined_df.columns:
        sub = combined_df[combined_df['dt'].isin(valid_dates)]
        hit_sl = sub['hit_stop_loss'].dropna()
        if len(hit_sl) > 0:
            print(f"触及止损卖出占比: {hit_sl.mean():.2%}（{int(hit_sl.sum())}/{len(hit_sl)} 只）")
    if 'take_profit_pct' in combined_df.columns:
        sub = combined_df[combined_df['dt'].isin(valid_dates)]['take_profit_pct'].dropna()
        if len(sub) > 0:
            print(
                f"动态止盈均值: {sub.mean():.2%}（中位 {sub.median():.2%}，"
                f"范围 {sub.min():.2%}~{sub.max():.2%}）"
            )
    if 'stop_loss_pct' in combined_df.columns:
        sub = combined_df[combined_df['dt'].isin(valid_dates)]['stop_loss_pct'].dropna()
        if len(sub) > 0:
            print(
                f"动态止损均值: {sub.mean():.2%}（中位 {sub.median():.2%}，"
                f"范围 {sub.min():.2%}~{sub.max():.2%}）"
            )
    if 'exit_type' in combined_df.columns:
        sub = combined_df[combined_df['dt'].isin(valid_dates)]['exit_type'].dropna()
        if len(sub) > 0:
            close_ratio = float((sub == 'close').mean())
            print(f"收盘卖出占比: {close_ratio:.2%}")

    commission_rate, transfer_fee_rate, stamp_tax_rate = 0.0003, 0.00001, 0.0005
    buy_cost_rate = commission_rate + transfer_fee_rate
    sell_cost_rate = commission_rate + transfer_fee_rate + stamp_tax_rate
    daily_stocks = {
        dt: set(combined_df[combined_df['dt'] == dt]['代码'].tolist())
        for dt in sorted(combined_df['dt'].unique())
    }
    sorted_dates = sorted(daily_stocks.keys())
    daily_costs = []
    for i, dt in enumerate(sorted_dates):
        if i == 0:
            buy_ratio, sell_ratio = 1.0, 0.0
        else:
            prev_stocks = daily_stocks[sorted_dates[i - 1]]
            curr_stocks = daily_stocks[dt]
            sell_ratio = len(prev_stocks - curr_stocks) / top_k if top_k > 0 else 0.0
            buy_ratio = len(curr_stocks - prev_stocks) / top_k if top_k > 0 else 0.0
        daily_costs.append(sell_ratio * sell_cost_rate + buy_ratio * buy_cost_rate)
    cost_series = pd.Series(daily_costs, index=sorted_dates)
    cost_series = cost_series.reindex(daily_strategy_return.index, fill_value=0.0)
    total_cost = float(cost_series.sum())
    print(f"\n交易手续费: 期间累计 {total_cost:.4%}")
    daily_strategy_return_net = daily_strategy_return - cost_series
    total_return_net = float(daily_strategy_return_net.sum())
    max_dd_net = float(
        (-(daily_strategy_return_net.cumsum() - daily_strategy_return_net.cumsum().cummax())).max()
    ) if len(daily_strategy_return_net) else 0.0
    calmar_net = (
        (total_return_net / max_dd_net)
        if max_dd_net > 0
        else (total_return_net if total_return_net <= 0 else np.inf)
    )
    print(
        f"扣除手续费后: 累计收益 {total_return_net:.4%}, "
        f"最大回撤 {max_dd_net:.4%}, 卡玛 {calmar_net:.4f}"
    )

    stats_df = combined_df.copy()
    stats_df['future_return'] = stats_df[eval_col]
    monthly_df = _compute_monthly_metrics(stats_df, daily_strategy_return, cost_series)
    if not monthly_df.empty:
        print("\n" + "=" * 60)
        print("分月评测指标")
        print("=" * 60)
        for _, row in monthly_df.iterrows():
            plr_str = (
                "∞"
                if (np.isinf(row['profit_loss_ratio']) and row['profit_loss_ratio'] > 0)
                else (
                    f"{row['profit_loss_ratio']:.2f}"
                    if np.isfinite(row['profit_loss_ratio'])
                    else "N/A"
                )
            )
            wr_stock = (
                f"{row['win_rate_stock']:.2%}"
                if np.isfinite(row['win_rate_stock'])
                else "N/A"
            )
            calmar_s = f"{row['calmar']:.4f}" if np.isfinite(row['calmar']) else "N/A"
            print(f"\n  {row['month']}: {int(row['n_days'])} 个交易日")
            print(
                f"    累计收益: {row['total_return']:.4%}, 日均: {row['mean_daily']:.4%}, "
                f"夏普: {row['sharpe']:.4f}, 最大回撤: {row['max_dd']:.4%}, 卡玛: {calmar_s}"
            )
            print(
                f"    日胜率: {row['win_rate_daily']:.2%}, "
                f"个股胜率: {wr_stock}, 盈亏比: {plr_str}"
            )
            print(f"    扣费后累计: {row['total_return_net']:.4%}")


def load_realized_return_table(
    data_csv: str,
    future_days: int,
    max_gap_days: int,
    *,
    take_profit_pct: float = 0.15,
    stop_loss_pct: float = 0.10,
    bracket_mode: str = 'hl',
    hl_bracket_window: int = 5,
    vol_bracket_window: int = 5,
    vol_bracket_k: float = 1.0,
) -> pd.DataFrame | None:
    """按 future_days 加载评估用实现收益表。"""
    if future_days == 1:
        dynamic_bracket = bracket_mode in ('hl', 'vol')
        if use_bracket_exit(take_profit_pct, stop_loss_pct, dynamic_bracket=dynamic_bracket):
            return compute_next_day_bracket_exit_return(
                data_csv,
                take_profit_pct=take_profit_pct,
                stop_loss_pct=stop_loss_pct,
                max_gap_days=max_gap_days,
                bracket_mode=bracket_mode,
                hl_bracket_window=hl_bracket_window,
                vol_bracket_window=vol_bracket_window,
                vol_bracket_k=vol_bracket_k,
            )
        return compute_next_day_high_vs_close_return(data_csv, max_gap_days=max_gap_days)
    print(
        f"  注意: future_days={future_days} 时仍使用 factor_predict 的收盘价持有收益口径"
    )
    return compute_future_return_nd(data_csv, future_days)


def main():
    import argparse
    from multiprocessing import Pool

    from factor_predict import (
        _init_search_worker,
        _worker_search_vol_lambda,
    )

    parser = argparse.ArgumentParser(
        description='因子预测（评估收益=止盈/止损/收盘卖出）'
    )
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--out', type=str, default=None)
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--last-days', type=int, default=1)
    parser.add_argument('--last-months', type=float, default=None)
    parser.add_argument('--start-date', type=str, default=None)
    parser.add_argument('--end-date', type=str, default=None)
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--future-days', type=int, default=1)
    parser.add_argument('--vol-window', type=int, default=20)
    parser.add_argument('--vol-lambda', type=float, default=0.0)
    parser.add_argument('--search-vol-lambda', action='store_true')
    parser.add_argument('--search-workers', type=int, default=24)
    parser.add_argument('--max-gap-days', type=int, default=3,
                        help='下一交易日间隔超过该天数则收益置 NaN（默认 3）')
    parser.add_argument('--bracket-mode', choices=('hl', 'vol', 'fixed'), default='hl',
                        help='止盈止损：hl=近N日最高/最低（默认）；vol=波动率；fixed=固定比例')
    parser.add_argument('--hl-bracket-window', type=int, default=5,
                        help='近 N 日最高/最低价窗口（默认 5，仅 bracket-mode=hl）')
    parser.add_argument('--vol-bracket-window', type=int, default=5,
                        help='波动率窗口（默认 5，仅 bracket-mode=vol）')
    parser.add_argument('--vol-bracket-k', type=float, default=1.0,
                        help='动态止盈止损 = k × N日波动率（默认 1.0，仅 bracket-mode=vol）')
    parser.add_argument('--take-profit-pct', type=float, default=0.15,
                        help='固定止盈比例（仅 bracket-mode=fixed）；设为 0 关闭止盈')
    parser.add_argument('--stop-loss-pct', type=float, default=0.10,
                        help='固定止损比例（仅 bracket-mode=fixed）；设为 0 关闭止损')
    args = parser.parse_args()

    dynamic_bracket = args.bracket_mode in ('hl', 'vol') and args.future_days == 1
    hl_bracket = args.bracket_mode == 'hl' and args.future_days == 1
    vol_bracket = args.bracket_mode == 'vol' and args.future_days == 1
    bracket_mode = args.future_days == 1 and use_bracket_exit(
        args.take_profit_pct, args.stop_loss_pct, dynamic_bracket=dynamic_bracket
    )

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    data_csv = args.data_csv or stock_data_path(base_dir)

    print("=" * 60)
    print("因子预测（线性回归权重 · 止盈止损/收盘卖出）")
    print("=" * 60)
    if args.future_days == 1:
        if bracket_mode:
            if hl_bracket:
                print(
                    f"  评估收益: T 收盘买入，止盈=近{args.hl_bracket_window}日最高价、"
                    f"止损=近{args.hl_bracket_window}日最低价（每股每天不同）；否则次日收盘卖出"
                )
            elif vol_bracket:
                print(
                    f"  评估收益: T 收盘买入，动态止盈/止损 = {args.vol_bracket_k}×"
                    f"{args.vol_bracket_window}日波动率（每股每天不同）；否则次日收盘卖出"
                )
            else:
                rules = []
                if args.stop_loss_pct and args.stop_loss_pct > 0:
                    rules.append(f"最低价触及 -{args.stop_loss_pct:.0%} → 止损卖出")
                if args.take_profit_pct and args.take_profit_pct > 0:
                    rules.append(f"最高价触及 +{args.take_profit_pct:.0%} → 止盈卖出")
                rules.append("否则 → 次日收盘价卖出")
                print("  评估收益: T 收盘买入，" + "；".join(rules))
        else:
            print("  评估收益: (T+1 最高价 - T 收盘价) / T 收盘价")
    else:
        print(f"  评估收益: 未来 {args.future_days} 日收盘价持有收益")

    print("\n[1/4] 加载因子值...")
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    print(f"  因子值: {factor_df.shape[0]} 行")

    unique_dates = sorted(factor_df['dt'].dropna().unique())
    if args.start_date is not None or args.end_date is not None:
        start_ts = pd.Timestamp(args.start_date) if args.start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(unique_dates[-1])
        dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        if not dates_to_use:
            dates_to_use = unique_dates[-1:]
        time_desc = f"固定区间 {start_ts.date()} ~ {end_ts.date()} 共{len(dates_to_use)}个交易日"
    elif args.last_months is not None:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=args.last_months)
        dates_to_use = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
        if not dates_to_use:
            dates_to_use = unique_dates[-1:]
        time_desc = f"最近{args.last_months}个月共{len(dates_to_use)}个交易日"
    else:
        last_n = max(1, args.last_days)
        dates_to_use = unique_dates[-last_n:] if len(unique_dates) >= last_n else unique_dates
        time_desc = f"最后{len(dates_to_use)}天"
    if (
        args.start_date is None
        and args.end_date is None
        and unique_dates
        and (not dates_to_use or dates_to_use[-1] != unique_dates[-1])
    ):
        dates_to_use = sorted(set(dates_to_use) | {unique_dates[-1]})
    print(f"  取 {time_desc}")

    print("\n[2/4] 加载线性回归权重...")
    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get('scale_mode') == 'per_stock':
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
        except FileNotFoundError as e:
            print(f"  警告: {e}，将使用全局标准化")
    predict_fn, alpha_cols = build_linear_predictor(
        scaling_params, linear_params, scale_per_stock, rolling_history_df=factor_df
    )
    print(f"  截距: {linear_params['intercept']:.6f}, 系数: {len(linear_params['coef'])} 个")
    print(f"  预测时: alpha - λ*vol_{args.vol_window}d，λ={args.vol_lambda}")

    vol_df = None
    if 'future_return' in factor_df.columns:
        vol_df = factor_df[['dt', '代码', 'future_return']].copy()
        vol_df = vol_df.sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(args.vol_window, min_periods=2).std()
        )
    else:
        vol_df = factor_df[['dt', '代码']].copy()
        vol_df['vol_20d'] = 0.0

    unbuyable_map = {}
    if FILTER_UNBUYABLE:
        unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use)

    ret_nd = None
    try:
        print(f"\n  从行情计算评估收益表 ({data_csv})...")
        ret_nd = load_realized_return_table(
            data_csv,
            args.future_days,
            args.max_gap_days,
            take_profit_pct=args.take_profit_pct,
            stop_loss_pct=args.stop_loss_pct,
            bracket_mode=args.bracket_mode if dynamic_bracket else 'fixed',
            hl_bracket_window=args.hl_bracket_window,
            vol_bracket_window=args.vol_bracket_window,
            vol_bracket_k=args.vol_bracket_k,
        )
        print(f"  有效评估样本: {len(ret_nd)} 行")
    except Exception as e:
        print(f"  警告: 无法从行情计算评估收益: {e}，将回退 factor_cache 的 future_return")

    if args.search_vol_lambda:
        print("\n[3/4] 预计算预测值并搜索 vol-lambda...")
        precomputed = []
        for d in dates_to_use:
            day_df = factor_df[factor_df['dt'] == d].copy()
            if day_df.empty:
                continue
            dt_norm = pd.Timestamp(d).normalize()
            exclude_codes = unbuyable_map.get(dt_norm, set())
            if exclude_codes:
                day_df_excl = day_df[~day_df['代码'].astype(str).isin(exclude_codes)]
                if len(day_df_excl) > 0:
                    day_df = day_df_excl
            if day_df.empty:
                continue
            day_df['predicted_return'] = predict_fn(day_df).values
            day_vol = vol_df[vol_df['dt'] == d][['代码', 'vol_20d']]
            day_df = day_df.merge(day_vol, on='代码', how='left')
            day_df['vol_20d'] = day_df['vol_20d'].fillna(0.0)
            precomputed.append(day_df[['dt', '代码', 'predicted_return', 'vol_20d']].copy())
        lambdas = [round(i / 100, 2) for i in range(101)]
        n_workers = max(1, args.search_workers)
        init_args = (precomputed, args.top, ret_nd, args.future_days)
        if n_workers <= 1:
            _init_search_worker(*init_args)
            results = [_worker_search_vol_lambda(lam) for lam in lambdas]
        else:
            with Pool(processes=n_workers, initializer=_init_search_worker, initargs=init_args) as pool:
                results = pool.map(_worker_search_vol_lambda, lambdas)
        df_res = pd.DataFrame(results)
        df_res['score'] = df_res['total_return_net'] + 0.5 * df_res['min_daily']
        best_lam = float(df_res.loc[df_res['score'].idxmax(), 'vol_lambda'])
        print(f"推荐 vol-lambda = {best_lam:.2f}")
        return None

    print("\n[3/4] 计算预测值并选股...")
    eval_desc = (
        '近N日高低止盈止损/收盘' if bracket_mode and hl_bracket
        else ('动态止盈止损/收盘' if bracket_mode and vol_bracket
              else ('止盈止损/收盘' if bracket_mode else '次日最高/前收'))
    )
    print(f"  执行顺序：① 排除涨停/停牌 → ② 选股(top_k) → ③ 计算评估收益（{eval_desc}）")
    combined_df, _ = run_prediction_with_vol_lambda(
        factor_df,
        vol_df,
        dates_to_use,
        predict_fn,
        args.vol_lambda,
        args.top,
        ret_nd=ret_nd,
        future_days=args.future_days,
        unbuyable_map=unbuyable_map,
    )
    if combined_df is None:
        print("  无有效预测数据")
        return None

    bracket_df = None
    if bracket_mode:
        try:
            bracket_df = compute_next_day_bracket_exit_return(
                data_csv,
                take_profit_pct=args.take_profit_pct,
                stop_loss_pct=args.stop_loss_pct,
                max_gap_days=args.max_gap_days,
                bracket_mode=args.bracket_mode,
                hl_bracket_window=args.hl_bracket_window,
                vol_bracket_window=args.vol_bracket_window,
                vol_bracket_k=args.vol_bracket_k,
            )
            combined_df = merge_exit_meta_to_combined(combined_df, bracket_df)
        except Exception as e:
            print(f"  警告: 卖出方式元数据合并失败 {e}")

    top_k = args.top
    print(f"\n[4/4] 结果（{time_desc}，每天前 {top_k} 只）")
    print("=" * 60)
    valid = combined_df['predicted_future_return'].notna()
    print(f"总行数: {len(combined_df)}")
    if args.future_days == 1:
        ret_label = (
            realized_ret_col(
                args.take_profit_pct, args.stop_loss_pct, dynamic_bracket=dynamic_bracket
            )
            if bracket_mode
            else '第二天（最高/前收）'
        )
    else:
        ret_label = f'未来{args.future_days}日'
    print(f"预测收益 - 均值: {combined_df.loc[valid, 'predicted_future_return'].mean():.6f}")
    if 'future_return' in combined_df.columns:
        both = combined_df[['predicted_future_return', 'future_return']].dropna(how='any')
        if len(both) >= 2:
            corr = both['predicted_future_return'].corr(both['future_return'])
            print(f"预测值与 {ret_label} 相关系数: {corr:.6f}")

        _print_strategy_stats(
            combined_df,
            eval_col='future_return',
            eval_label=ret_label,
            top_k=top_k,
            future_days=args.future_days,
        )

    if args.out:
        base_cols = ['dt', '代码', 'predicted_future_return']
        alpha_cols_out = sorted(
            [c for c in combined_df.columns if c.startswith('alpha_') and c[6:].isdigit()],
            key=lambda x: int(x.split('_')[1]),
        )
        out_df = (
            combined_df[base_cols + alpha_cols_out].copy()
            if alpha_cols_out
            else combined_df[base_cols].copy()
        )
        alpha_names = load_alpha_names(cache_dir)
        if alpha_cols_out and alpha_names:
            out_df = out_df.rename(
                columns={c: alpha_names.get(c, c) for c in alpha_cols_out}
            )
        ret_col = (
            realized_ret_col(
                args.take_profit_pct, args.stop_loss_pct, dynamic_bracket=dynamic_bracket
            )
            if args.future_days == 1
            else f'未来{args.future_days}日真实收益率'
        )
        if 'future_return' in combined_df.columns:
            out_df[ret_col] = combined_df['future_return'].values
        else:
            out_df[ret_col] = np.nan
        if bracket_mode and 'exit_type' in combined_df.columns:
            out_df[EXIT_TYPE_COL] = combined_df['exit_type'].map(_EXIT_TYPE_LABEL).fillna('')
        if dynamic_bracket and 'take_profit_pct' in combined_df.columns:
            out_df['动态止盈比例'] = combined_df['take_profit_pct'].values
            out_df['动态止损比例'] = combined_df['stop_loss_pct'].values
        if hl_bracket and 'near_high' in combined_df.columns:
            out_df[f'近{args.hl_bracket_window}日最高价'] = combined_df['near_high'].values
            out_df[f'近{args.hl_bracket_window}日最低价'] = combined_df['near_low'].values
        if vol_bracket and 'vol' in combined_df.columns:
            out_df[f'波动率_{args.vol_bracket_window}日'] = combined_df['vol'].values

        index_excel = index_data_path(base_dir)
        if os.path.exists(index_excel):
            try:
                out_df['指数涨跌幅'] = pd.to_datetime(out_df['dt']).map(load_index_pct(index_excel))
            except Exception:
                out_df['指数涨跌幅'] = np.nan
        if os.path.exists(data_csv):
            try:
                name_df = pd.read_csv(data_csv, encoding='utf-8-sig', usecols=['代码', '简称'])
                name_df = name_df.drop_duplicates(subset=['代码'], keep='first')
                out_df = out_df.merge(name_df, on='代码', how='left').rename(columns={'简称': '股票名称'})
            except Exception:
                out_df['股票名称'] = ''
        out_df['代码'] = out_df['代码'].astype(str)
        beta_df = load_index_residualize_betas(cache_dir)
        if beta_df is not None:
            out_df = out_df.merge(beta_df, on='代码', how='left')
        else:
            out_df['b0'] = np.nan
            out_df['b1'] = np.nan
        out_df['dt'] = pd.to_datetime(out_df['dt'])
        try:
            out_df['行业类型'] = get_industry_for_df(out_df[['dt', '代码']].copy(), base_dir, verbose=False)
        except Exception:
            out_df['行业类型'] = '未知'

        col_order = [
            'dt', '代码', '股票名称', 'b0', 'b1', '行业类型',
            'predicted_future_return', ret_col, '指数涨跌幅',
        ]
        if bracket_mode and EXIT_TYPE_COL in out_df.columns:
            col_order.insert(col_order.index(ret_col) + 1, EXIT_TYPE_COL)
        dyn_cols = [
            c for c in (
                f'近{args.hl_bracket_window}日最高价',
                f'近{args.hl_bracket_window}日最低价',
                f'波动率_{args.vol_bracket_window}日',
                '动态止盈比例',
                '动态止损比例',
            )
            if c in out_df.columns
        ]
        insert_at = col_order.index(ret_col) + (
            2 if bracket_mode and EXIT_TYPE_COL in out_df.columns else 1
        )
        for i, dyn_col in enumerate(dyn_cols):
            col_order.insert(insert_at + i, dyn_col)
        alpha_renamed = [alpha_names.get(c, c) for c in alpha_cols_out] if alpha_cols_out else []
        col_order += [c for c in alpha_renamed if c in out_df.columns]
        out_df = out_df[[c for c in col_order if c in out_df.columns]]

        out_dir = os.path.join(base_dir, 'data')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(args.out))
        out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存: {out_path}")

    return combined_df


if __name__ == '__main__':
    main()
