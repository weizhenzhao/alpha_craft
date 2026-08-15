#!/usr/bin/env python3
"""
止盈/止损参数网格搜索（factor_predict_next_high 口径）。

在固定选股结果下，对 take-profit-pct × stop-loss-pct 做网格搜索（默认各 20 档，共 400 组）。
选股只计算一次，每组参数在多进程中仅重算 bracket 收益与策略指标。

用法:
  python3 factor_predict_next_high_gridsearch.py \\
      --top 5 --start-date 2025-01-01 --end-date 2026-12-31 --vol-lambda 0 --workers 24

  python3 factor_predict_next_high_gridsearch.py --out data/tp_sl_gridsearch.csv
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

try:
    from factor_gen.factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        _compute_metrics,
        build_linear_predictor,
        load_factor_values,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        load_unbuyable_stocks,
        run_prediction_with_vol_lambda,
    )
    from factor_gen.factor_predict_next_high import _load_daily_ohlc
    from factor_gen.stock_data import stock_data_path
except ImportError:
    from factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        _compute_metrics,
        build_linear_predictor,
        load_factor_values,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        load_unbuyable_stocks,
        run_prediction_with_vol_lambda,
    )
    from factor_predict_next_high import _load_daily_ohlc
    from stock_data import stock_data_path


_WORKER_PICKS: pd.DataFrame | None = None
_WORKER_TOP_K: int = 5
_WORKER_FUTURE_DAYS: int = 1


def prepare_ohlc_next_panel(data_csv: str, max_gap_days: int = 3) -> pd.DataFrame:
    """预计算 T 收盘与 T+1 高/低/收，供 bracket 收益向量化。"""
    raw = _load_daily_ohlc(data_csv, with_low=True)
    g = raw.groupby('代码', sort=False)
    close_t = raw['收盘价(元)']
    high_next = g['最高价(元)'].shift(-1)
    low_next = g['最低价(元)'].shift(-1)
    close_next = g['收盘价(元)'].shift(-1)
    next_dt = g['dt'].shift(-1)
    gap_days = (next_dt - raw['dt']).dt.days
    invalid = (
        gap_days.isna()
        | (gap_days > max_gap_days)
        | (close_t <= 0)
        | close_t.isna()
    )
    out = raw[['dt', '代码']].copy()
    out['close_t'] = close_t.values
    out['high_next'] = high_next.values
    out['low_next'] = low_next.values
    out['close_next'] = close_next.values
    out['invalid'] = invalid.fillna(True).values
    out['代码'] = out['代码'].astype(str)
    out['dt'] = pd.to_datetime(out['dt'])
    return out


def bracket_returns_for_picks(
    picks: pd.DataFrame,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> pd.DataFrame:
    """对选股结果计算 bracket 收益列 future_return。"""
    df = picks.copy()
    close_t = df['close_t'].astype(float)
    high_next = df['high_next'].astype(float)
    low_next = df['low_next'].astype(float)
    close_next = df['close_next'].astype(float)
    invalid = df['invalid'].astype(bool)

    high_ret = (high_next - close_t) / close_t
    low_ret = (low_next - close_t) / close_t
    close_ret = (close_next - close_t) / close_t

    use_sl = stop_loss_pct and stop_loss_pct > 0
    use_tp = take_profit_pct and take_profit_pct > 0
    hit_sl = (low_ret <= -stop_loss_pct) if use_sl else pd.Series(False, index=df.index)
    hit_tp = ((high_ret >= take_profit_pct) & ~hit_sl) if use_tp else pd.Series(False, index=df.index)

    conditions = []
    choices = []
    if use_sl:
        conditions.append((hit_sl & ~invalid).values)
        choices.append(-float(stop_loss_pct))
    if use_tp:
        conditions.append((hit_tp & ~invalid).values)
        choices.append(float(take_profit_pct))

    if conditions:
        ret = np.select(conditions, choices, default=close_ret.values)
    else:
        ret = close_ret.values

    ret = pd.Series(ret, index=df.index).where(~invalid)
    df['future_return'] = ret.values
    df['hit_take_profit'] = (hit_tp & ~invalid).fillna(False).values
    df['hit_stop_loss'] = (hit_sl & ~invalid).fillna(False).values
    return df.dropna(subset=['future_return'])


def compute_extended_metrics(combined_df: pd.DataFrame, top_k: int, future_days: int) -> dict:
    """策略指标；评分与 factor_predict vol-lambda 搜索一致。"""
    base = _compute_metrics(
        combined_df,
        top_k,
        exclude_last_n=future_days if future_days >= 1 else None,
    )
    daily = combined_df.groupby('dt')['future_return'].mean()
    if len(daily) > 1 and future_days >= 1:
        sorted_dates = sorted(daily.index)
        to_drop = (
            sorted_dates[-future_days:]
            if len(sorted_dates) >= future_days
            else [sorted_dates[-1]]
        )
        daily = daily.drop(to_drop, errors='ignore')
    daily = daily.dropna()
    if len(daily) < 2:
        return {
            **base,
            'total_return': 0.0,
            'mean_daily': 0.0,
            'sharpe': 0.0,
            'win_rate_daily': 0.0,
            'win_rate_stock': 0.0,
            'hit_take_profit_ratio': 0.0,
            'hit_stop_loss_ratio': 0.0,
            'close_exit_ratio': 0.0,
            'score': 0.0,
        }

    mean_daily_raw = float(daily.mean())
    if abs(mean_daily_raw) > 0.5:
        daily = daily / 100.0
    std_daily = float(daily.std()) or 1e-10
    total_return = float(daily.sum())
    sharpe = float(daily.mean() / std_daily * np.sqrt(252))
    win_rate_daily = float((daily > 0).mean())

    valid_dates = set(daily.index)
    sub = combined_df[combined_df['dt'].isin(valid_dates)]
    stock_ret = sub['future_return'].dropna()
    win_rate_stock = float((stock_ret > 0).mean()) if len(stock_ret) else 0.0

    hit_tp = float(sub['hit_take_profit'].mean()) if 'hit_take_profit' in sub.columns else 0.0
    hit_sl = float(sub['hit_stop_loss'].mean()) if 'hit_stop_loss' in sub.columns else 0.0
    close_ratio = float(1.0 - hit_tp - hit_sl)

    score = float(base['total_return_net'] + 0.5 * base['min_daily'])

    return {
        **base,
        'total_return': total_return,
        'mean_daily': float(daily.mean()),
        'sharpe': sharpe,
        'win_rate_daily': win_rate_daily,
        'win_rate_stock': win_rate_stock,
        'hit_take_profit_ratio': hit_tp,
        'hit_stop_loss_ratio': hit_sl,
        'close_exit_ratio': close_ratio,
        'score': score,
    }


def _init_grid_worker(picks_with_ohlc: pd.DataFrame, top_k: int, future_days: int) -> None:
    global _WORKER_PICKS, _WORKER_TOP_K, _WORKER_FUTURE_DAYS
    _WORKER_PICKS = picks_with_ohlc
    _WORKER_TOP_K = top_k
    _WORKER_FUTURE_DAYS = future_days


def _worker_eval_params(params: tuple[float, float]) -> dict:
    take_profit_pct, stop_loss_pct = params
    df = bracket_returns_for_picks(_WORKER_PICKS, take_profit_pct, stop_loss_pct)
    metrics = compute_extended_metrics(df, _WORKER_TOP_K, _WORKER_FUTURE_DAYS)
    return {
        'take_profit_pct': take_profit_pct,
        'stop_loss_pct': stop_loss_pct,
        **metrics,
    }


def precompute_picks(
    *,
    cache_dir: str,
    data_csv: str,
    dates_to_use: list,
    top_k: int,
    vol_lambda: float,
    vol_window: int,
    future_days: int,
) -> pd.DataFrame:
    """运行一次选股，返回带 OHLC 的 picks（与 tp/sl 无关）。"""
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])

    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get('scale_mode') == 'per_stock':
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
        except FileNotFoundError:
            pass
    predict_fn, _ = build_linear_predictor(
        scaling_params, linear_params, scale_per_stock, rolling_history_df=factor_df
    )

    if 'future_return' in factor_df.columns:
        vol_df = factor_df[['dt', '代码', 'future_return']].copy()
        vol_df = vol_df.sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(vol_window, min_periods=2).std()
        )
    else:
        vol_df = factor_df[['dt', '代码']].copy()
        vol_df['vol_20d'] = 0.0

    unbuyable_map = {}
    if FILTER_UNBUYABLE:
        unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use)

    combined_df, _ = run_prediction_with_vol_lambda(
        factor_df,
        vol_df,
        dates_to_use,
        predict_fn,
        vol_lambda,
        top_k,
        ret_nd=None,
        future_days=future_days,
        unbuyable_map=unbuyable_map,
    )
    if combined_df is None or combined_df.empty:
        raise RuntimeError('选股结果为空')

    ohlc = prepare_ohlc_next_panel(data_csv)
    picks = combined_df[['dt', '代码']].copy()
    picks['代码'] = picks['代码'].astype(str)
    picks['dt'] = pd.to_datetime(picks['dt'])
    picks = picks.merge(ohlc, on=['dt', '代码'], how='left')
    picks = picks.dropna(subset=['close_t'])
    return picks


def build_param_grid(step: float, min_pct: float, max_pct: float) -> list[tuple[float, float]]:
    vals = [round(min_pct + i * step, 4) for i in range(int(round((max_pct - min_pct) / step)) + 1)]
    vals = [v for v in vals if min_pct - 1e-9 <= v <= max_pct + 1e-9]
    return [(tp, sl) for tp in vals for sl in vals]


def resolve_dates(factor_df: pd.DataFrame, start_date: str | None, end_date: str | None) -> list:
    unique_dates = sorted(factor_df['dt'].dropna().unique())
    if start_date is not None or end_date is not None:
        start_ts = pd.Timestamp(start_date) if start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(end_date) if end_date else pd.Timestamp(unique_dates[-1])
        return [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
    return unique_dates


def main():
    parser = argparse.ArgumentParser(description='止盈/止损网格搜索（factor_predict_next_high）')
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--out', type=str, default='data/tp_sl_gridsearch.csv')
    parser.add_argument('--start-date', type=str, default='2025-01-01')
    parser.add_argument('--end-date', type=str, default='2026-12-31')
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--future-days', type=int, default=1)
    parser.add_argument('--vol-window', type=int, default=20)
    parser.add_argument('--vol-lambda', type=float, default=0.0)
    parser.add_argument('--max-gap-days', type=int, default=3)
    parser.add_argument('--workers', type=int, default=None, help='并行进程数，默认 min(24, CPU)')
    parser.add_argument('--min-pct', type=float, default=0.01, help='网格下限（含）')
    parser.add_argument('--max-pct', type=float, default=0.20, help='网格上限（含）')
    parser.add_argument('--step', type=float, default=0.01, help='网格步长')
    parser.add_argument(
        '--rank-by',
        type=str,
        default='score',
        choices=['score', 'total_return_net', 'calmar', 'sharpe', 'total_return'],
        help='最佳参数排序依据（默认 score=扣费后累计+0.5×单日最大跌幅）',
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    data_csv = args.data_csv or stock_data_path(base_dir)
    n_workers = args.workers or min(24, os.cpu_count() or 4)

    grid = build_param_grid(args.step, args.min_pct, args.max_pct)
    print('=' * 70)
    print('止盈/止损网格搜索')
    print('=' * 70)
    print(f"  区间: [{args.min_pct:.2f}, {args.max_pct:.2f}] 步长 {args.step:.2f}")
    print(f"  组合数: {len(grid)}，并行进程: {n_workers}")
    print(f"  选股: top={args.top}, vol-lambda={args.vol_lambda}, {args.start_date} ~ {args.end_date}")
    print(f"  排序依据: {args.rank_by}")

    t0 = time.time()
    print('\n[1/2] 预计算选股（与 tp/sl 无关，只算一次）...')
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    dates_to_use = resolve_dates(factor_df, args.start_date, args.end_date)
    if not dates_to_use:
        raise ValueError('日期区间无有效交易日')
    print(f"  交易日数: {len(dates_to_use)}")

    picks = precompute_picks(
        cache_dir=cache_dir,
        data_csv=data_csv,
        dates_to_use=dates_to_use,
        top_k=args.top,
        vol_lambda=args.vol_lambda,
        vol_window=args.vol_window,
        future_days=args.future_days,
    )
    print(f"  选股样本: {len(picks)} 行（{time.time() - t0:.1f}s）")

    print(f'\n[2/2] 网格评估 {len(grid)} 组...')
    t1 = time.time()
    if n_workers <= 1:
        _init_grid_worker(picks, args.top, args.future_days)
        results = [_worker_eval_params(p) for p in grid]
    else:
        with Pool(
            processes=n_workers,
            initializer=_init_grid_worker,
            initargs=(picks, args.top, args.future_days),
        ) as pool:
            results = pool.map(_worker_eval_params, grid, chunksize=8)
    print(f"  完成，耗时 {time.time() - t1:.1f}s")

    df_res = pd.DataFrame(results)
    rank_col = args.rank_by
    if rank_col not in df_res.columns:
        rank_col = 'score'
    df_res = df_res.sort_values(rank_col, ascending=False).reset_index(drop=True)

    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(base_dir, out_path)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    df_res.to_csv(out_path, index=False, encoding='utf-8-sig')

    best = df_res.iloc[0]
    print('\n' + '=' * 70)
    print(f"最佳参数（按 {rank_col}）")
    print('=' * 70)
    print(f"  take-profit-pct = {best['take_profit_pct']:.2f}")
    print(f"  stop-loss-pct   = {best['stop_loss_pct']:.2f}")
    print(f"  扣费后累计收益  = {best['total_return_net']:.4%}")
    print(f"  累计收益(未扣费) = {best['total_return']:.4%}")
    print(f"  夏普            = {best['sharpe']:.4f}")
    print(f"  卡玛(扣费后)    = {best['calmar']:.4f}")
    print(f"  评分 score      = {best['score']:.6f}")
    print(f"  止盈触及占比    = {best['hit_take_profit_ratio']:.2%}")
    print(f"  止损触及占比    = {best['hit_stop_loss_ratio']:.2%}")
    print(f"\n推荐命令:")
    print(
        f"  python3 factor_predict_next_high.py --top {args.top} "
        f"--start-date {args.start_date} --end-date {args.end_date} "
        f"--vol-lambda {args.vol_lambda} "
        f"--take-profit-pct {best['take_profit_pct']:.2f} "
        f"--stop-loss-pct {best['stop_loss_pct']:.2f} "
        f"--out data/predict_linear_next_high.csv"
    )
    print(f"\n全部结果已保存: {out_path}")
    print('=' * 70)

    print('\nTop 10:')
    show_cols = [
        'take_profit_pct', 'stop_loss_pct', 'total_return_net', 'total_return',
        'sharpe', 'calmar', 'score', 'hit_take_profit_ratio', 'hit_stop_loss_ratio',
    ]
    print(df_res[show_cols].head(10).to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
