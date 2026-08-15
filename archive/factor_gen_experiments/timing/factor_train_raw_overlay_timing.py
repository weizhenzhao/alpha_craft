#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在不修改 factor_train_raw.py 的前提下，对训练区间内因子缓存做线性预测 + 「指数收跌才开仓」择时，
并仿真：单只股票至多持有 2 段 future_return；两段收益算术累加，累计 ≤ -stop-loss-pct% 则两段末清仓（对齐 strategy_v8）。

数据来源与 factor_predict 一致：factor_cache/{factor_values,scaling_params,linear_weights.json}
指数涨跌幅：(默认) data/csi800_jq_index_daily.csv

示例:
  python -m factor_gen.factor_train_raw_overlay_timing --train-before 2024-12-31 \\
      --train-years 2023,2024 --top 5 --vol-lambda 0 --stop-loss-pct 4
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


try:
    from factor_gen.factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        load_factor_values,
        load_index_pct,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        build_linear_predictor,
        load_unbuyable_stocks,
        run_prediction_with_vol_lambda,
        compute_future_return_nd,
    )
    from factor_gen.timing_overlay_common import (
        fwd_map_future_return_panel,
        index_pct_map,
        normalized_stop_loss_fraction,
        picks_by_dt_from_combined_sorted,
        simulate_timing_overlay,
        summarize_overlay_vs_baseline,
    )
    from factor_gen.index_data import index_data_path
    from factor_gen.stock_data import stock_data_path
except ImportError:  # 直接脚本运行 python factor_train_raw_overlay_timing.py
    sys.path.insert(0, PROJECT_ROOT)
    from factor_gen.factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        load_factor_values,
        load_index_pct,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        build_linear_predictor,
        load_unbuyable_stocks,
        run_prediction_with_vol_lambda,
        compute_future_return_nd,
    )
    from factor_gen.timing_overlay_common import (
        fwd_map_future_return_panel,
        index_pct_map,
        normalized_stop_loss_fraction,
        picks_by_dt_from_combined_sorted,
        simulate_timing_overlay,
        summarize_overlay_vs_baseline,
    )
    from index_data import index_data_path
    from stock_data import stock_data_path


def parse_args():
    p = argparse.ArgumentParser(description='训练区间评估：线性预测 + strategy_v8 风格择时叠加')
    p.add_argument('--cache-dir', type=str, default=None, help=f'默认 {FACTOR_CACHE_DIR}')
    p.add_argument('--data-csv', type=str, default=None, help='行情 CSV')
    p.add_argument('--index-excel', type=str, default=None, help='指数日频数据（默认 jq csv）')
    p.add_argument('--train-before', type=str, default=None, help='只使用 dt < 该日期 的样本（可选）')
    p.add_argument('--train-years', type=str, default=None, help='只使用逗号分隔年份，例如 2022,2023')
    p.add_argument('--start-date', type=str, default=None)
    p.add_argument('--end-date', type=str, default=None)
    p.add_argument('--last-days', type=int, default=None, help='截取最近 N 个交易日（与 factor_predict 语义一致；与 start/end 冲突时 start/end 优先）')
    p.add_argument('--vol-lambda', type=float, default=0.0)
    p.add_argument('--vol-window', type=int, default=20)
    p.add_argument('--top', type=int, default=5)
    p.add_argument('--future-days', type=int, default=1, help='与 factor_predict 一致，通常为 1（次日收益）')
    p.add_argument('--deploy-fraction', type=float, default=1.0, help='每 cohort 开仓使用当前账面现金的比例')
    p.add_argument('--stop-loss-pct', type=float, default=4.0, help='累计止损阈值（百分比点，默认 4 即 -4%）')
    p.add_argument('--hold-trading-steps', type=int, default=2, help='与未来 future_return 对齐的至多持有段数（默认 2）')
    p.add_argument('--initial-capital', type=float, default=1.0)
    p.add_argument('--allow-same-code-overlap', action='store_true')
    p.add_argument('--skip-unbuyable-filter', action='store_true',
                   help='跳过涨停/停牌过滤（大行情 CSV 时可加快）')
    return p.parse_args()


def main():
    args = parse_args()
    cache_dir = args.cache_dir or os.path.join(PROJECT_ROOT, FACTOR_CACHE_DIR)
    data_csv = args.data_csv or stock_data_path(PROJECT_ROOT)

    print('=' * 60)
    print('factor_train_raw 择时叠加回测（不修改原版训练脚本）')
    print('=' * 60)

    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt']).dt.normalize()

    if args.train_before:
        cutoff = pd.Timestamp(args.train_before)
        factor_df = factor_df[factor_df['dt'] < cutoff.normalize()]
        print(f"  train-before: dt < {cutoff.date()}, 剩余 {factor_df.shape[0]} 行")
    if args.train_years:
        years = {int(y.strip()) for y in args.train_years.split(',') if y.strip()}
        factor_df = factor_df[factor_df['dt'].dt.year.isin(years)]
        print(f"  train-years: {sorted(years)}, 剩余 {factor_df.shape[0]} 行")

    uniq = sorted(factor_df['dt'].dropna().unique())
    if not uniq:
        print('因子表无日期，退出')
        return 1

    if args.start_date or args.end_date:
        dt0 = pd.Timestamp(args.start_date) if args.start_date else uniq[0]
        dt1 = pd.Timestamp(args.end_date) if args.end_date else uniq[-1]
        dates_to_use = [d for d in uniq if dt0 <= pd.Timestamp(d) <= dt1]
    elif args.last_days:
        last_n = max(1, int(args.last_days))
        dates_to_use = uniq[-last_n:] if len(uniq) >= last_n else uniq
    else:
        dates_to_use = uniq

    dates_to_use = [pd.Timestamp(d).normalize() for d in dates_to_use]

    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get('scale_mode') == 'per_stock':
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
        except FileNotFoundError:
            pass
    predict_fn, _alpha_cols = build_linear_predictor(
        scaling_params, linear_params, scale_per_stock, rolling_history_df=factor_df
    )

    vol_df = factor_df[['dt', '代码']].copy()
    if 'future_return' in factor_df.columns:
        vol_df['future_return'] = factor_df['future_return'].values
        vol_df = vol_df.sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(args.vol_window, min_periods=2).std()
        )
    else:
        vol_df['vol_20d'] = 0.0

    unbuyable_map = {}
    if FILTER_UNBUYABLE and os.path.exists(data_csv) and not args.skip_unbuyable_filter:
        unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use)

    ret_nd = None
    if args.future_days > 1:
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
            ret_nd['dt'] = pd.to_datetime(ret_nd['dt']).dt.normalize()
        except Exception as exc:
            print(f'警告: future-days>1 时加载 N 日收益失败: {exc}')
            ret_nd = None

    combined_df, metrics = run_prediction_with_vol_lambda(
        factor_df,
        vol_df,
        dates_to_use,
        predict_fn,
        args.vol_lambda,
        args.top,
        ret_nd=ret_nd,
        future_days=max(1, args.future_days),
        unbuyable_map=unbuyable_map,
    )
    if combined_df is None or combined_df.empty:
        print('无 combined_df')
        return 1

    combined_df['dt'] = pd.to_datetime(combined_df['dt']).dt.normalize()
    fwd_map = fwd_map_future_return_panel(factor_df)
    picks_by_dt = picks_by_dt_from_combined_sorted(combined_df)

    index_excel = args.index_excel or index_data_path(PROJECT_ROOT)
    if os.path.exists(index_excel):
        try:
            s = load_index_pct(index_excel)
            s.index = pd.to_datetime(pd.Index(s.index)).normalize()
            ix_map = index_pct_map(s)
        except Exception as exc:
            print(f'警告: 读取指数数据失败，择时将全部视为不可开仓: {exc}')
            ix_map = {}
    else:
        print(f'警告: 未找到指数文件 {index_excel} ，择时使用空映射（将无法开仓）。')
        ix_map = {}

    trade_dates = sorted(set(factor_df['dt']).intersection(set(dates_to_use)))
    stop_frac = normalized_stop_loss_fraction(args.stop_loss_pct)

    sim = simulate_timing_overlay(
        trade_dates=trade_dates,
        picks_by_dt=picks_by_dt,
        fwd_map=fwd_map,
        index_ret_by_dt=ix_map,
        top_k=int(args.top),
        hold_days=int(args.hold_trading_steps),
        stop_cum=stop_frac,
        deploy_fraction=float(args.deploy_fraction),
        initial_cash=float(args.initial_capital),
        allow_same_code_overlap=args.allow_same_code_overlap,
    )

    b_txt, o_txt = summarize_overlay_vs_baseline(combined_df, sim, args.initial_capital)
    print('\n' + '-' * 60)
    print('基准对比（参见 factor_predict.py 同日 top 换股逻辑）')
    print(b_txt if b_txt else '无 future_return：无法计算 baseline。')
    print('\n择时叠加仿真结果')
    print(o_txt)
    print('-' * 60)
    if metrics:
        print(f"内部 metrics (unchanged predictor): net={metrics.get('total_return_net', np.nan)}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
