#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在不修改 factor_predict.py 的前提下，对指定日期区间的线性选股结果套用择时叠加规则，
并写出带指数涨跌、是否满足开仓门控、是否与仿真开仓列对齐的补充 CSV。

择时开仓：指数 Excel 当日涨跌幅 < 0（strategy_v8 风格）。
仿真：每笔持仓至多 2 段 future_return；两段收益算术相加，合计 ≤ -stop-loss-pct% 则第二段末按累计止损清仓（对齐 strategy_v8）。

示例:
  python -m factor_gen.factor_predict_overlay_timing --last-days 250 --top 5 \\
      --out data/predict_linear_timing_overlay.csv --lots-out timing_lots.csv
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
        load_alpha_names,
        load_factor_values,
        load_index_pct,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        build_linear_predictor,
        load_unbuyable_stocks,
        load_index_residualize_betas,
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
except ImportError:
    sys.path.insert(0, PROJECT_ROOT)
    from factor_gen.factor_predict import (
        FACTOR_CACHE_DIR,
        FILTER_UNBUYABLE,
        load_alpha_names,
        load_factor_values,
        load_index_pct,
        load_linear_weights,
        load_scaling_params,
        load_scaling_params_per_stock,
        build_linear_predictor,
        load_unbuyable_stocks,
        load_index_residualize_betas,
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
    p = argparse.ArgumentParser(description='预测输出：线性模型 + 指数择时 + 持仓两日止损仿真')
    p.add_argument('--cache-dir', type=str, default=None)
    p.add_argument('--data-csv', type=str, default=None)
    p.add_argument('--index-excel', type=str, default=None)
    p.add_argument('--last-days', type=int, default=30)
    p.add_argument('--last-months', type=float, default=None)
    p.add_argument('--start-date', type=str, default=None)
    p.add_argument('--end-date', type=str, default=None)
    p.add_argument('--vol-lambda', type=float, default=0.0)
    p.add_argument('--vol-window', type=int, default=20)
    p.add_argument('--top', type=int, default=5)
    p.add_argument('--future-days', type=int, default=1)
    p.add_argument('--deploy-fraction', type=float, default=1.0)
    p.add_argument('--stop-loss-pct', type=float, default=4.0, help='默认 4 表示百分之 -4（累计）')
    p.add_argument('--hold-trading-steps', type=int, default=2)
    p.add_argument('--initial-capital', type=float, default=1.0)
    p.add_argument('--allow-same-code-overlap', action='store_true')
    p.add_argument('--out', type=str, required=True, help='保存到项目 data/ 下（仅文件名或含 data/）')
    p.add_argument('--lots-out', type=str, default=None, help='可选：Lot 明细 CSV 文件名')
    p.add_argument('--skip-unbuyable-filter', action='store_true',
                   help='跳过涨停/停牌过滤（大行情 CSV 时可明显加速）')
    return p.parse_args()


def normalize_ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def main():
    args = parse_args()
    cache_dir = args.cache_dir or os.path.join(PROJECT_ROOT, FACTOR_CACHE_DIR)
    data_csv = args.data_csv or stock_data_path(PROJECT_ROOT)

    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt']).dt.normalize()

    unique_dates = sorted(factor_df['dt'].dropna().unique())

    if args.start_date or args.end_date:
        start_ts = pd.Timestamp(args.start_date) if args.start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(unique_dates[-1])
        dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
    elif args.last_months is not None:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=float(args.last_months))
        dates_to_use = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
    else:
        last_n = max(1, args.last_days)
        dates_to_use = unique_dates[-last_n:] if len(unique_dates) >= last_n else unique_dates

    dates_to_use = [normalize_ts(d) for d in dates_to_use]
    if args.start_date is None and args.end_date is None and unique_dates and (
        not dates_to_use or dates_to_use[-1] != unique_dates[-1]
    ):
        dates_to_use = sorted(set(dates_to_use) | {unique_dates[-1]})

    if args.start_date or args.end_date:
        ts0 = pd.Timestamp(args.start_date) if args.start_date else pd.Timestamp(unique_dates[0])
        ts1 = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(unique_dates[-1])
        time_desc = f'固定区间 {ts0.date()} ~ {ts1.date()} 共 {len(dates_to_use)} 个交易日'
    elif args.last_months is not None:
        time_desc = f'最近 {args.last_months} 个月共 {len(dates_to_use)} 个交易日'
    else:
        time_desc = f'最后 {len(dates_to_use)} 天'

    print('=' * 60)
    print('因子预测（线性回归）+ 指数择时叠加')
    print('=' * 60)

    print('\n[1/5] 加载因子值...')
    print(f'  因子值: {factor_df.shape[0]} 行')
    print(f'  取 {time_desc}')
    if dates_to_use:
        sd = pd.Timestamp(dates_to_use[0]).strftime('%Y-%m-%d')
        ed = pd.Timestamp(dates_to_use[-1]).strftime('%Y-%m-%d')
        print(f'  预测数据区间: {sd} 至 {ed}')

    print('\n[2/5] 加载线性回归权重...')
    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get('scale_mode') == 'per_stock':
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
            print(f'  已加载按股票标准化参数: {len(scale_per_stock)} 只股票')
        except FileNotFoundError as e:
            print(f'  警告: {e}，将使用全局标准化')
    elif linear_params.get('scale_mode') == 'daily_cross_section':
        gs = linear_params.get('global_scale_columns') or {}
        if gs:
            print(f'  标准化模式: 市场指数列全样本 z-score（{len(gs)} 列）+ 其余列按日横截面（std 下限 0.01）')
        else:
            print(f'  标准化模式: 每天横截面（当日所有股票归一化，std 下限 0.01）')
    predict_fn, _alpha_cols_loaded = build_linear_predictor(
        scaling_params, linear_params, scale_per_stock, rolling_history_df=factor_df
    )
    print(f'  截距: {linear_params["intercept"]:.6f}, 系数: {len(linear_params["coef"])} 个')
    print(f'  预测时: alpha - λ*vol_{args.vol_window}d，λ={args.vol_lambda}')
    print(f'  评估收益: 未来 {args.future_days} 日收益率')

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
        if unbuyable_map:
            n_excl = sum(len(s) for s in unbuyable_map.values())
            print(f'  已加载涨停/停牌过滤: {len(unbuyable_map)} 天共 {n_excl} 条不可买入记录')
    elif args.skip_unbuyable_filter:
        print('  已跳过涨停/停牌过滤 (--skip-unbuyable-filter)')
    elif not FILTER_UNBUYABLE:
        print('  FACTOR_PREDICT.FILTER_UNBUYABLE=False，不使用涨停/停牌过滤')

    ret_nd = None
    print('\n[3/5] 计算预测值并选股...')
    print('  执行顺序：① 排除涨停/停牌 → ② 选股(top_k) → ③ 合并未来收益')
    if args.future_days > 1:
        print(f'  计算未来 {args.future_days} 日收益率（从 {data_csv}）...')
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
            ret_nd['dt'] = pd.to_datetime(ret_nd['dt']).dt.normalize()
        except Exception as exc:
            print(f'  警告: compute_future_return_nd 失败 {exc}')
            ret_nd = None

    combined_df, _metrics = run_prediction_with_vol_lambda(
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
        print('  无有效预测数据')
        return 1
    print(f'  combined_df: {combined_df.shape[0]} 行（约 {combined_df["dt"].nunique()} 个交易日 × top {args.top}）')

    combined_df['dt'] = pd.to_datetime(combined_df['dt']).dt.normalize()

    index_excel = args.index_excel or index_data_path(PROJECT_ROOT)
    print('\n[4/5] 择时叠加仿真（指数收跌开仓、两段收益算术累加、累计止损）...')
    print(f'  指数数据: {index_excel}（存在={"是" if os.path.exists(index_excel) else "否"}）')
    print(f'  deploy_fraction={args.deploy_fraction}, stop_loss_pct={args.stop_loss_pct}, hold_steps={args.hold_trading_steps}')

    fwd_map = fwd_map_future_return_panel(factor_df)
    picks_by_dt = picks_by_dt_from_combined_sorted(combined_df)

    if os.path.exists(index_excel):
        try:
            s = load_index_pct(index_excel)
            s.index = pd.to_datetime(pd.Index(s.index)).normalize()
            ix_map = index_pct_map(s)
            ix_numeric = pd.Series(ix_map).sort_index()
        except Exception as exc:
            print(f'  警告: 读取指数失败 {exc}')
            ix_map = {}
            ix_numeric = pd.Series(dtype=float)
    else:
        print(f'  警告: 指数文件不存在，timing 列为空')
        ix_map = {}
        ix_numeric = pd.Series(dtype=float)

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

    print(f'  择时仿真: cohort_opened={sim.n_cohorts_opened}, lots={len(sim.lots)}, final_cash={sim.final_cash:.6f}')
    print('\n  [基准 vs 叠加]')
    b_txt, o_txt = summarize_overlay_vs_baseline(combined_df, sim, args.initial_capital)
    print(f'  {b_txt}' if b_txt else '  (无 baseline)')
    print(f'  {o_txt}' if o_txt else '')

    print('\n[5/5] 合并导出（行情简称→股票名称、择时列、写 CSV）...')

    out_df = combined_df.copy()
    if len(ix_numeric):
        out_df['timing_index_ret'] = out_df['dt'].map(ix_numeric.to_dict())
        out_df['timing_index_ret'] = out_df['timing_index_ret'].where(out_df['timing_index_ret'].notna(), np.nan)
    else:
        out_df['timing_index_ret'] = np.nan

    ix = pd.to_numeric(out_df['timing_index_ret'], errors='coerce')
    out_df['timing_gate_pass'] = (ix < 0).fillna(False).astype(int)

    lot_keys = {(normalize_ts(L.entry_dt), str(L.code)) for L in sim.lots}

    def _mk_key(row):
        return (normalize_ts(row['dt']), str(row['代码']))

    mk = [_mk_key(row) for _, row in out_df.iterrows()]
    out_df['timing_sim_opened_stock'] = [1 if k in lot_keys else 0 for k in mk]

    alpha_names = load_alpha_names(cache_dir)
    alpha_cols = sorted([c for c in combined_df.columns if c.startswith('alpha_') and c[6:].isdigit()],
                        key=lambda x: int(x.split('_')[1]))
    rename_cols = {c: alpha_names.get(c, c) for c in alpha_cols}
    out_df = out_df.rename(columns=rename_cols)

    # 与 factor_predict.main 一致：从行情 CSV 合并 简称 → 股票名称
    out_df['股票名称'] = ''
    if os.path.exists(data_csv):
        try:
            nd = pd.read_csv(data_csv, encoding='utf-8-sig', low_memory=False, usecols=['代码', '简称'])
            nd = nd.drop_duplicates(subset=['代码'], keep='first')
            out_df = out_df.merge(nd, on='代码', how='left')
            out_df = out_df.rename(columns={'简称': '股票名称'})
            print(f'  已合并股票简称: {data_csv}')
        except Exception as ex:
            out_df['股票名称'] = ''
            print(f'  警告: 未合并股票名称（读取 {data_csv} 失败）：{ex}')
    else:
        print(f'  警告: data_csv 不存在 ({data_csv})，股票名称列为空')

    out_df['代码'] = out_df['代码'].astype(str)
    beta_df = load_index_residualize_betas(cache_dir)
    if beta_df is not None:
        out_df = out_df.merge(beta_df, on='代码', how='left')
    else:
        out_df['b1'] = np.nan
        out_df['b0'] = np.nan

    pref = [
        'dt', '代码', '股票名称', 'b0', 'b1', 'predicted_future_return',
        'timing_index_ret', 'timing_gate_pass', 'timing_sim_opened_stock',
    ]
    rest = [c for c in out_df.columns if c not in pref]
    out_ordered = out_df[pref + rest]

    out_dir = os.path.join(PROJECT_ROOT, 'data')
    os.makedirs(out_dir, exist_ok=True)
    out_path = args.out.strip()
    if not os.path.dirname(out_path):
        out_path = os.path.join(out_dir, os.path.basename(out_path))
    else:
        # 若为相对路径，统一落到根 data 或其子目录（用户显式前缀）
        if not os.path.isabs(out_path):
            out_path = os.path.join(PROJECT_ROOT, out_path)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    out_ordered.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'  主表: {out_path}')

    if args.lots_out:
        lots_df = pd.DataFrame([
            dict(
                cohort_id=L.cohort_id,
                entry_dt=L.entry_dt,
                exit_dt=L.exit_dt,
                代码=L.code,
                seg1_ret=L.seg1_ret,
                seg2_ret=L.seg2_ret,
                realized_ret=L.realized_ret,
                notional=L.notional,
                reason=L.exit_reason,
            )
            for L in sim.lots
        ])
        if os.path.exists(data_csv):
            try:
                nd = pd.read_csv(data_csv, encoding='utf-8-sig', low_memory=False, usecols=['代码', '简称'])
                nd = nd.drop_duplicates(subset=['代码'], keep='first')
                lots_df = lots_df.merge(nd, on='代码', how='left')
                lots_df = lots_df.rename(columns={'简称': '股票名称'})
                lots_df['股票名称'] = lots_df['股票名称'].fillna('')
            except Exception:
                lots_df['股票名称'] = ''
        else:
            lots_df['股票名称'] = ''
        cols = ['cohort_id', 'entry_dt', 'exit_dt', '代码', '股票名称', 'seg1_ret', 'seg2_ret', 'realized_ret', 'notional', 'reason']
        lots_df = lots_df[[c for c in cols if c in lots_df.columns]]
        lp = args.lots_out.strip()
        if not os.path.dirname(lp):
            lp = os.path.join(out_dir, os.path.basename(lp))
        elif not os.path.isabs(lp):
            lp = os.path.join(PROJECT_ROOT, lp)
        lots_df.to_csv(lp, index=False, encoding='utf-8-sig')
        print(f'  Lot 明细: {lp}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
