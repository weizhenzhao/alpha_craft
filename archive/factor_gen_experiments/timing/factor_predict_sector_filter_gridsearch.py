#!/usr/bin/env python3
"""
板块后筛选参数网格搜索：sector-filter-window × sector-filter-top-n。

预测函数与 factor_values 只加载一次；全区间 predicted_return 只算一次；
每个 window 的动量表只构建一次，网格各组仅做板块筛选 + 排序。

用法:
  python3 factor_gen/factor_predict_sector_filter_gridsearch.py \\
      --start-date 2025-01-01 --end-date 2026-12-31 \\
      --top 5 --vol-lambda 0

  python3 factor_gen/factor_predict_sector_filter_gridsearch.py \\
      --windows 3,5,7,10,15,20 --top-n-list 3,5,7,10,15,20 \\
      --out data/sector_filter_gridsearch.csv
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

try:
    from factor_gen.factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        _compute_metrics,
        build_linear_predictor,
        compute_future_return_nd,
        load_alpha_names,
        load_factor_values,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        load_unbuyable_stocks,
    )
    from factor_gen.sector_post_filter import apply_sector_momentum_filter
    from factor_gen.sector_post_filter import (
        SectorPostFilterConfig,
        build_sector_momentum_lookup,
    )
    from factor_gen.stock_data import stock_data_path
except ImportError:
    from factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        _compute_metrics,
        build_linear_predictor,
        compute_future_return_nd,
        load_alpha_names,
        load_factor_values,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        load_unbuyable_stocks,
    )
    from sector_post_filter import apply_sector_momentum_filter
    from sector_post_filter import (
        SectorPostFilterConfig,
        build_sector_momentum_lookup,
    )
    from stock_data import stock_data_path


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(',') if x.strip()]


def resolve_dates(
    factor_df: pd.DataFrame,
    *,
    start_date: str | None,
    end_date: str | None,
    last_days: int | None,
    last_months: float | None,
) -> tuple[list, str]:
    unique_dates = sorted(factor_df['dt'].dropna().unique())
    if start_date is not None or end_date is not None:
        start_ts = pd.Timestamp(start_date) if start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(end_date) if end_date else pd.Timestamp(unique_dates[-1])
        dates = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        desc = f'固定区间 {start_ts.date()} ~ {end_ts.date()}'
    elif last_months is not None:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=last_months)
        dates = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
        desc = f'最近 {last_months} 个月'
    elif last_days is not None:
        n = max(1, last_days)
        dates = unique_dates[-n:] if len(unique_dates) >= n else unique_dates
        desc = f'最后 {len(dates)} 天'
    else:
        dates = unique_dates
        desc = '全部交易日'
    if not dates:
        dates = unique_dates[-1:]
    return dates, f'{desc}（{len(dates)} 天）'


def precompute_prediction_days(
    factor_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    dates_to_use: list,
    predict_fn,
    unbuyable_map: dict,
) -> list[pd.DataFrame]:
    """predict_fn 只执行一次；后续网格仅改板块筛选与 top_k 排序。"""
    extra_cols = []
    if 'future_return' in factor_df.columns:
        extra_cols.append('future_return')
    if '行业类型' in factor_df.columns:
        extra_cols.append('行业类型')
    base_cols = ['dt', '代码', 'predicted_return', 'vol_20d'] + extra_cols

    precomputed: list[pd.DataFrame] = []
    for d in dates_to_use:
        day_df = factor_df[factor_df['dt'] == d].copy()
        if len(day_df) == 0:
            continue
        dt_norm = pd.Timestamp(d).normalize()
        exclude_codes = unbuyable_map.get(dt_norm, set())
        if exclude_codes:
            day_df_excl = day_df[~day_df['代码'].astype(str).isin(exclude_codes)]
            if len(day_df_excl) > 0:
                day_df = day_df_excl
        if len(day_df) == 0:
            continue
        day_df['predicted_return'] = predict_fn(day_df).values
        day_vol = vol_df[vol_df['dt'] == d][['代码', 'vol_20d']]
        day_df = day_df.merge(day_vol, on='代码', how='left')
        day_df['vol_20d'] = day_df['vol_20d'].fillna(0.0)
        precomputed.append(day_df[base_cols].copy())
    return precomputed


def eval_one(
    *,
    window: int | None,
    top_n: int | None,
    precomputed: list[pd.DataFrame],
    vol_lambda: float,
    top_k: int,
    ret_nd: pd.DataFrame | None,
    future_days: int,
    momentum_by_window: dict[int, pd.DataFrame],
    base_dir: str,
    enabled: bool,
) -> dict:
    if not enabled:
        sector_cfg = SectorPostFilterConfig(enabled=False)
        mom_lookup = None
        w, n = None, None
    else:
        w = int(window)
        n = int(top_n)
        sector_cfg = SectorPostFilterConfig(window=w, top_n=n, enabled=True)
        mom_lookup = momentum_by_window.get(w)

    top_per_day_list: list[pd.DataFrame] = []
    for day_df in precomputed:
        day_df = day_df.copy()
        day_df['predicted_future_return'] = day_df['predicted_return'] - vol_lambda * day_df['vol_20d']
        if sector_cfg.enabled and mom_lookup is not None:
            signal_dt = day_df['dt'].iloc[0]
            day_df, _ = apply_sector_momentum_filter(
                day_df,
                signal_dt,
                mom_lookup,
                sector_cfg,
                base_dir=base_dir,
            )
        day_df = day_df.sort_values('predicted_future_return', ascending=False).head(top_k)
        top_per_day_list.append(day_df)

    if not top_per_day_list:
        metrics = {'total_return_net': 0.0, 'min_daily': 0.0, 'calmar': 0.0}
    else:
        combined_df = pd.concat(top_per_day_list, ignore_index=True)
        if ret_nd is not None and not ret_nd.empty:
            combined_df = combined_df.drop(columns=['future_return'], errors='ignore')
            combined_df = combined_df.merge(ret_nd, on=['dt', '代码'], how='left')
            combined_df = combined_df.rename(columns={'future_return_nd': 'future_return'})
        exclude_last_n = future_days if future_days >= 1 else None
        metrics = _compute_metrics(combined_df, top_k, exclude_last_n=exclude_last_n)

    score = float(metrics['total_return_net'] + 0.5 * metrics['min_daily'])
    return {
        'sector_filter_enabled': enabled,
        'sector_filter_window': w,
        'sector_filter_top_n': n,
        'total_return_net': float(metrics['total_return_net']),
        'min_daily': float(metrics['min_daily']),
        'calmar': float(metrics['calmar']) if np.isfinite(metrics['calmar']) else np.nan,
        'score': score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description='板块后筛选 window × top_n 网格搜索（线性模型 factor_predict 口径）'
    )
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--out', type=str, default='data/sector_filter_gridsearch.csv')
    parser.add_argument('--start-date', type=str, default='2025-01-01')
    parser.add_argument('--end-date', type=str, default='2026-12-31')
    parser.add_argument('--last-days', type=int, default=None)
    parser.add_argument('--last-months', type=float, default=None)
    parser.add_argument('--top', type=int, default=5, help='每日选股数')
    parser.add_argument('--future-days', type=int, default=1)
    parser.add_argument('--vol-window', type=int, default=20)
    parser.add_argument('--vol-lambda', type=float, default=0.0)
    parser.add_argument(
        '--windows',
        type=str,
        default='3,5,7,10,15,20',
        help='动量窗口候选，逗号分隔（交易日数）',
    )
    parser.add_argument(
        '--top-n-list',
        type=str,
        default='3,5,7,10,15,20,25,31',
        help='保留板块数候选，逗号分隔',
    )
    parser.add_argument(
        '--include-no-filter',
        action='store_true',
        help='额外评估不启用板块筛选的基线',
    )
    parser.add_argument(
        '--rank-by',
        type=str,
        default='score',
        choices=['score', 'total_return_net', 'calmar'],
        help='最佳参数排序依据（默认 score=扣费后累计+0.5×单日最大跌幅）',
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    data_csv = args.data_csv or stock_data_path(base_dir)
    windows = parse_int_list(args.windows)
    top_n_list = parse_int_list(args.top_n_list)
    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(base_dir, out_path)

    print('=' * 70)
    print('板块后筛选网格搜索')
    print('=' * 70)
    print(f'  windows: {windows}')
    print(f'  top_n:   {top_n_list}')
    print(f'  组合数:  {len(windows) * len(top_n_list)}'
          + (' +1 无筛选基线' if args.include_no_filter else ''))
    print(f'  选股 top={args.top}, vol-lambda={args.vol_lambda}, future-days={args.future_days}')
    print(f'  排序: {args.rank_by}')

    t0 = time.time()
    print('\n[1/3] 加载数据与预测函数...')
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    dates_to_use, time_desc = resolve_dates(
        factor_df,
        start_date=args.start_date,
        end_date=args.end_date,
        last_days=args.last_days,
        last_months=args.last_months,
    )
    print(f'  评估区间: {time_desc}')

    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get('scale_mode') == 'per_stock':
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
        except FileNotFoundError:
            pass
    name_map = load_alpha_names(cache_dir)
    predict_fn, _ = build_linear_predictor(
        scaling_params,
        linear_params,
        scale_per_stock,
        rolling_history_df=factor_df,
        name_map=name_map,
    )

    if 'future_return' in factor_df.columns:
        vol_df = factor_df[['dt', '代码', 'future_return']].copy()
        vol_df = vol_df.sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(args.vol_window, min_periods=2).std()
        )
    else:
        vol_df = factor_df[['dt', '代码']].copy()
        vol_df['vol_20d'] = 0.0

    unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}

    ret_nd = None
    if args.future_days > 1:
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
        except Exception as e:
            print(f'  警告: 加载 {args.future_days} 日收益失败 {e}')

    print('\n[2/4] 预计算预测值（全区间仅一次）...')
    t_pre = time.time()
    precomputed = precompute_prediction_days(
        factor_df, vol_df, dates_to_use, predict_fn, unbuyable_map,
    )
    print(f'  {len(precomputed)} 个交易日, 耗时 {time.time() - t_pre:.1f}s')

    print('\n[3/4] 预计算各 window 板块动量表...')
    momentum_by_window: dict[int, pd.DataFrame] = {}
    for w in windows:
        if w <= 0:
            continue
        mom = build_sector_momentum_lookup(factor_df, name_map, w, base_dir=base_dir)
        momentum_by_window[w] = mom
        n_days = len(mom) if mom is not None and not mom.empty else 0
        print(f'  window={w}: {n_days} 个交易日 × {len(mom.columns) if n_days else 0} 个行业')

    print('\n[4/4] 网格评估（仅板块筛选 + 排序，不重复预测）...')
    rows: list[dict] = []
    if args.include_no_filter:
        rows.append(
            eval_one(
                window=None,
                top_n=None,
                precomputed=precomputed,
                vol_lambda=args.vol_lambda,
                top_k=args.top,
                ret_nd=ret_nd,
                future_days=args.future_days,
                momentum_by_window=momentum_by_window,
                base_dir=base_dir,
                enabled=False,
            )
        )

    total = len(windows) * len(top_n_list)
    done = 0
    for w in windows:
        if w <= 0:
            print(f'  跳过无效 window={w}')
            continue
        for n in top_n_list:
            if n <= 0:
                continue
            done += 1
            row = eval_one(
                window=w,
                top_n=n,
                precomputed=precomputed,
                vol_lambda=args.vol_lambda,
                top_k=args.top,
                ret_nd=ret_nd,
                future_days=args.future_days,
                momentum_by_window=momentum_by_window,
                base_dir=base_dir,
                enabled=True,
            )
            rows.append(row)
            if done % 10 == 0 or done == total:
                print(f'  进度 {done}/{total}')

    df_res = pd.DataFrame(rows)
    df_res = df_res.sort_values(args.rank_by, ascending=False, na_position='last').reset_index(drop=True)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    df_res.to_csv(out_path, index=False, encoding='utf-8-sig')

    print('\n' + '=' * 70)
    print('Top 10 参数组合')
    print('=' * 70)
    show_cols = [
        'sector_filter_enabled', 'sector_filter_window', 'sector_filter_top_n',
        'total_return_net', 'min_daily', 'calmar', 'score',
    ]
    for _, r in df_res.head(10).iterrows():
        if r['sector_filter_enabled']:
            label = f"window={int(r['sector_filter_window'])} top_n={int(r['sector_filter_top_n'])}"
        else:
            label = '无板块筛选'
        calmar_s = f"{r['calmar']:.4f}" if pd.notna(r['calmar']) and np.isfinite(r['calmar']) else 'N/A'
        print(
            f"  {label}: 扣费后累计 {r['total_return_net']:.4%}, "
            f"单日最大跌幅 {r['min_daily']:.4%}, 卡玛 {calmar_s}, score {r['score']:.4f}"
        )

    best = df_res.iloc[0]
    print('\n' + '=' * 70)
    print('推荐参数')
    print('=' * 70)
    if best['sector_filter_enabled']:
        print(
            f"  --sector-filter-window {int(best['sector_filter_window'])} "
            f"--sector-filter-top-n {int(best['sector_filter_top_n'])}"
        )
    else:
        print('  --no-sector-filter')
    print(f'  结果已保存: {out_path}')
    print(f'  耗时: {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
