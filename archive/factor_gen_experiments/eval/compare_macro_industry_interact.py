#!/usr/bin/env python3
"""对比 baseline cache 与 宏观×行业情感偏离 模型的测试集选股与收益。"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from factor_gen.factor_predict import (
    load_factor_values,
    load_scaling_params,
    load_linear_weights,
    build_linear_predictor,
    run_prediction_with_vol_lambda,
    _compute_metrics,
)


def _top5_overlap(a: pd.DataFrame, b: pd.DataFrame, dates) -> float:
    overs = []
    for d in dates:
        sa = set(a[a['dt'] == d]['代码'].astype(str))
        sb = set(b[b['dt'] == d]['代码'].astype(str))
        if sa and sb:
            overs.append(len(sa & sb) / 5)
    return float(np.mean(overs)) if overs else float('nan')


def run_cache(cache_dir: str, factor_df: pd.DataFrame, dates, vol_df):
    scaling = load_scaling_params(cache_dir)
    linear = load_linear_weights(cache_dir)
    predict_fn, _ = build_linear_predictor(scaling, linear, None, rolling_history_df=factor_df)
    return run_prediction_with_vol_lambda(
        factor_df, vol_df, dates, predict_fn, 0.0, 5,
        future_days=1,
    )


def main():
    base_cache = os.path.join(PROJECT_ROOT, 'factor_cache_news')
    interact_cache = os.path.join(PROJECT_ROOT, 'factor_cache_news_macro_ind')

    dates_filter = lambda df: df[
        (pd.to_datetime(df['dt']) >= '2025-01-01')
        & (pd.to_datetime(df['dt']) <= '2025-12-31')
    ]

    print('=' * 60)
    print('宏观×行业情感偏离 — 对比测试 (2025)')
    print('=' * 60)

    for name, cache in [('baseline', base_cache), ('macro_ind_interact', interact_cache)]:
        if not os.path.isdir(cache):
            print(f'  跳过 {name}: 无目录 {cache}')
            continue
        fv = load_factor_values(cache)
        fv['dt'] = pd.to_datetime(fv['dt'])
        dates = sorted(dates_filter(fv)['dt'].unique())
        vol_df = fv[['dt', '代码', 'future_return']].sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(20, min_periods=2).std()
        )
        comb, met = run_cache(cache, fv, dates, vol_df)
        print(f'\n[{name}] cache={cache}')
        print(f'  n_coef={len(load_linear_weights(cache)["coef"])}')
        print(f'  ret_net={met["total_return_net"]:.4f} min_daily={met["min_daily"]:.4f} calmar={met["calmar"]:.4f}')

    if os.path.isdir(base_cache) and os.path.isdir(interact_cache):
        fv0 = load_factor_values(base_cache)
        fv1 = load_factor_values(interact_cache)
        fv0['dt'] = pd.to_datetime(fv0['dt'])
        fv1['dt'] = pd.to_datetime(fv1['dt'])
        dates = sorted(
            set(dates_filter(fv0)['dt'].unique()) & set(dates_filter(fv1)['dt'].unique())
        )
        vol_df = fv0[['dt', '代码', 'future_return']].sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(20, min_periods=2).std()
        )
        c0, m0 = run_cache(base_cache, fv0, dates, vol_df)
        c1, m1 = run_cache(interact_cache, fv1, dates, vol_df)
        print(f'\n[对比] Top5 日均重合率: {_top5_overlap(c0, c1, dates):.3f}')
        print(f'  累计收益差 (interact - base): {m1["total_return_net"] - m0["total_return_net"]:.4f}')
        w = load_linear_weights(interact_cache)['coef']
        import json
        expr_path = os.path.join(interact_cache, 'alpha_expressions.json')
        with open(expr_path, encoding='utf-8') as f:
            exprs = json.load(f)
        for e in exprs:
            if e.get('expression') == '宏观×行业情感偏离':
                print(f'  交互项系数 alpha_{e["alpha_idx"]}: {w[e["alpha_idx"]]:.6f}')
                break


if __name__ == '__main__':
    main()
