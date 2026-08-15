#!/usr/bin/env python3
"""
新闻情感 XGBoost 超参网格搜索（特征工程与 factor_train_news_sentiment_xgb 一致）。

默认：2020-2024 全量训练，按测试集（默认 2025-2026）Spearman IC 选优（无验证集）。
搜完后可用 --refit-full 保存最优模型到 cache。

示例：
  python3 -m factor_gen.factor_train_news_sentiment_xgb_gridsearch --quick
  python3 -m factor_gen.factor_train_news_sentiment_xgb_gridsearch --max-combos 100 --jobs 8
  python3 -m factor_gen.factor_train_news_sentiment_xgb_gridsearch --refit-full --cache-dir factor_cache_news_xgb
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("请安装 xgboost: pip install xgboost") from e

try:
    from .factor_train_news_sentiment_xgb import (
        FACTOR_CACHE_NEWS_XGB,
        save_xgb_news_cache,
    )
    from .factor_train_news_sentiment import (
        ALPHA_LOAD_FROM_CSV,
        INDEX_BETA_EXPR_NAMES,
        add_macro_industry_interaction_factors,
        add_news_sentiment_factors,
        filter_df_by_news_panel,
        load_sentiment_panel,
        neutralize_news_sentiment_columns,
        news_global_scale_alpha_cols,
        _clip_X_by_mad,
        _filter_unbuyable,
        _init_neutralize_worker,
        _neutralize_one_col,
        _scale_matrix,
    )
    from .factor_train_raw import (
        add_extra_factors,
        add_index_beta_factors,
        load_alpha_values_from_csv,
        load_unbuyable_stocks,
        residualize_future_return_against_index,
    )
    from .factor_calculate import load_and_prepare_data, compute_future_return
    from .industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log
    from .stock_data import stock_data_path
except ImportError:
    _PKG = os.path.dirname(os.path.abspath(__file__))
    if _PKG not in sys.path:
        sys.path.insert(0, _PKG)
    from factor_train_news_sentiment_xgb import FACTOR_CACHE_NEWS_XGB, save_xgb_news_cache
    from factor_train_news_sentiment import (
        ALPHA_LOAD_FROM_CSV,
        INDEX_BETA_EXPR_NAMES,
        add_macro_industry_interaction_factors,
        add_news_sentiment_factors,
        filter_df_by_news_panel,
        load_sentiment_panel,
        neutralize_news_sentiment_columns,
        news_global_scale_alpha_cols,
        _clip_X_by_mad,
        _filter_unbuyable,
        _init_neutralize_worker,
        _neutralize_one_col,
        _scale_matrix,
    )
    from factor_train_raw import (
        add_extra_factors,
        add_index_beta_factors,
        load_alpha_values_from_csv,
        load_unbuyable_stocks,
        residualize_future_return_against_index,
    )
    from factor_calculate import load_and_prepare_data, compute_future_return
    from industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log
    from stock_data import stock_data_path

from multiprocessing import Pool, cpu_count


@dataclass
class GridFitData:
    """网格搜索拟合/评测用数组（可 pickle 传给子进程）。"""
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    df_train_ic: pd.DataFrame
    df_test: pd.DataFrame


_GRID_FIT: GridFitData | None = None
_GRID_SEED: int = 42


def _init_grid_worker(fit_data: GridFitData, seed: int) -> None:
    global _GRID_FIT, _GRID_SEED
    _GRID_FIT = fit_data
    _GRID_SEED = seed


def _fit_combo_worker(task: tuple[int, dict]) -> tuple[int, dict]:
    combo_idx, params = task
    assert _GRID_FIT is not None
    row = fit_score_one(params, _GRID_FIT, seed=_GRID_SEED)
    return combo_idx, row


def grid_fit_data_from_prepared(data: PreparedData) -> GridFitData:
    return GridFitData(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        y_test=data.y_test,
        df_train_ic=data.df_full.loc[data.train_idx, ['dt', '代码']].copy(),
        df_test=data.df_test,
    )


@dataclass
class PreparedData:
    X_full: pd.DataFrame
    df_full: pd.DataFrame
    valid_exprs: list
    feature_columns: list[str]
    global_scale_columns: dict
    index_residualize_meta: dict | None
    residualize_label: bool
    train_idx: pd.Index
    test_idx: pd.Index
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    df_test: pd.DataFrame
    train_before: str
    test_years: list[int]


def spearman_ic_metrics(
    pred: np.ndarray,
    df_part: pd.DataFrame,
    y: np.ndarray,
) -> tuple[float, float, int]:
    """返回 (mean_ic, icir, n_days)。"""
    ic_df = df_part[['dt', '代码']].copy()
    ic_df['fused'] = pred
    ic_df['future_return'] = y
    ic_df = ic_df.dropna(how='any')
    daily_ics = []
    for _, g in ic_df.groupby('dt'):
        if len(g) < 2:
            continue
        ic = g['fused'].corr(g['future_return'], method='spearman')
        if np.isfinite(ic):
            daily_ics.append(ic)
    if not daily_ics:
        return np.nan, np.nan, 0
    mean_ic = float(np.mean(daily_ics))
    std_ic = float(np.std(daily_ics, ddof=1)) if len(daily_ics) > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 0 else 0.0
    return mean_ic, icir, len(daily_ics)


def default_param_grid(quick: bool = False) -> list[dict]:
    if quick:
        grid = {
            'max_depth': [3, 4, 5],
            'n_estimators': [60, 80],
            'reg_lambda': [10, 20],
            'learning_rate': [0.05],
            'subsample': [0.8],
            'colsample_bytree': [0.8],
            'reg_alpha': [1.0],
            'min_child_weight': [1],
            'gamma': [0.0],
        }
    else:
        grid = {
            'max_depth': [3, 4, 5, 6],
            'n_estimators': [50, 80, 120],
            'reg_lambda': [5, 10, 20],
            'learning_rate': [0.03, 0.05, 0.08],
            'subsample': [0.7, 0.8],
            'colsample_bytree': [0.6, 0.8],
            'reg_alpha': [0.5, 1.0, 2.0],
            'min_child_weight': [1,25, 50,75, 100],
            'gamma': [0.0, 0.05],
        }
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


def prepare_data(args) -> PreparedData:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_csv = args.data_csv or stock_data_path(base_dir)
    sentiment_csv = args.sentiment_csv or os.path.join(
        base_dir, 'cls_news', 'data', 'sentiment_panel_all.csv'
    )
    alpha_dir = args.alpha_dir or os.path.join(base_dir, 'alphas', 'Alphas191', '2026')
    train_years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    fit_years = train_years

    print("\n[1/3] 加载数据与特征（仅一次）...")
    panel = load_sentiment_panel(sentiment_csv)
    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt'])
    df_full['future_return'] = compute_future_return(df_full)
    df_full = filter_df_by_news_panel(df_full, panel)

    index_residualize_meta = None
    if args.index_residual or not args.no_index_beta_feature:
        train_mask = df_full['dt'] < pd.Timestamp(args.train_before)
        if train_years:
            train_mask &= pd.to_datetime(df_full['dt']).dt.year.isin(train_years)
        cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS_XGB)
        df_full, index_residualize_meta = residualize_future_return_against_index(
            df_full,
            base_dir,
            train_mask,
            min_obs_per_stock=args.index_residual_min_obs,
            excel_path=args.index_excel,
            cache_dir=cache_dir,
            data_csv=data_csv,
            residualize_label=args.index_residual,
        )

    alpha_names = (
        [x.strip() for x in args.alpha_list.split(',') if x.strip()]
        if args.alpha_list else ALPHA_LOAD_FROM_CSV
    )
    X_full, valid_exprs = load_alpha_values_from_csv(alpha_dir, alpha_names, df_full)
    cols = [f'alpha_{i}' for i, _ in valid_exprs]
    X_full = X_full[cols].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1e10, 1e10)

    df_fit = df_full[
        (df_full['dt'] < pd.Timestamp(args.train_before))
        & (pd.to_datetime(df_full['dt']).dt.year.isin(fit_years))
    ].copy()
    dates_fit = sorted(df_fit['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_fit)
    if unbuyable_map:
        df_fit = _filter_unbuyable(df_fit, unbuyable_map)

    if not args.no_mad:
        X_full = _clip_X_by_mad(X_full, df_full, cols, k=args.mad_k, n_workers=args.workers)

    df_work = df_full[['dt', '代码']].copy()
    df_work['行业类型'] = get_industry_for_df(df_work, base_dir)
    df_work['总市值(万元)'] = (
        pd.to_numeric(df_full['总市值(万元)'], errors='coerce').fillna(0).values
        if '总市值(万元)' in df_full.columns else 0.0
    )
    n_workers = min(args.workers or 4, len(cols), os.cpu_count() or 4)
    if n_workers <= 1:
        for col in cols:
            df_work['_val'] = X_full[col].values
            df_work['_val'] = neutralize_by_industry(df_work, '_val', '行业类型', 'dt').values
            df_work['_val'] = neutralize_by_mcap_log(df_work, '_val', '总市值(万元)', 'dt').values
            X_full[col] = df_work['_val'].values
    else:
        tasks = [(col, X_full[col].values.copy()) for col in cols]
        with Pool(processes=n_workers, initializer=_init_neutralize_worker, initargs=(df_work, args.seed)) as pool:
            for col, values in pool.map(_neutralize_one_col, tasks):
                X_full[col] = values

    X_full, valid_exprs = add_extra_factors(df_full, X_full, valid_exprs, base_dir)
    X_full, valid_exprs = add_news_sentiment_factors(df_full, X_full, valid_exprs, panel)
    if args.macro_industry_interact and '宏观情感得分' in panel.columns:
        X_full, valid_exprs = add_macro_industry_interaction_factors(
            df_full, X_full, valid_exprs, panel
        )
    neutralize_news_sentiment_columns(df_work, X_full, valid_exprs)
    if index_residualize_meta:
        betas_path = os.path.join(
            args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS_XGB),
            index_residualize_meta.get('betas_file', 'index_residualize_betas.csv'),
        )
        if os.path.exists(betas_path):
            betas_df = pd.read_csv(betas_path, encoding='utf-8-sig')
            X_full, valid_exprs = add_index_beta_factors(df_full, X_full, valid_exprs, betas_df)

    feature_columns = list(X_full.columns)

    train_idx = X_full.index.intersection(df_fit.index)
    train_idx = train_idx.intersection(df_fit.loc[train_idx, 'future_return'].dropna().index)

    dt_train = df_fit.loc[train_idx, 'dt']
    X_scaled, global_scale_columns = _scale_matrix(
        X_full.loc[train_idx], dt_train, valid_exprs, fit_global_from_X=X_full.loc[train_idx]
    )

    def _clip_arr(X: pd.DataFrame) -> np.ndarray:
        return np.clip(np.nan_to_num(X.values.astype(np.float64), nan=0.0), -5.0, 5.0)

    print(f"  训练样本: {len(train_idx)} 行（年份 {fit_years}）")
    print(f"  特征数: {len(feature_columns)}")

    df_test = df_full[pd.to_datetime(df_full['dt']).dt.year.isin(test_years)].copy()
    test_idx = X_full.index.intersection(df_test.index)
    test_idx = test_idx.intersection(df_test['future_return'].dropna().index)
    if len(test_idx) >= 2:
        X_test_scaled, _ = _scale_matrix(
            X_full.loc[test_idx],
            df_test.loc[test_idx, 'dt'],
            valid_exprs,
            global_scale_columns=global_scale_columns,
        )
        X_test = _clip_arr(X_test_scaled)
        y_test = df_test.loc[test_idx, 'future_return'].values.astype(np.float64)
        df_test_part = df_test.loc[test_idx, ['dt', '代码']]
        print(f"  测试样本: {len(test_idx)} 行（年份 {test_years}）")
    else:
        X_test = np.empty((0, len(feature_columns)), dtype=np.float64)
        y_test = np.array([], dtype=np.float64)
        df_test_part = pd.DataFrame(columns=['dt', '代码'])
        print(f"  警告: 测试样本不足（年份 {test_years}），test_ic 将为 NaN")

    return PreparedData(
        X_full=X_full,
        df_full=df_full,
        valid_exprs=valid_exprs,
        feature_columns=feature_columns,
        global_scale_columns=global_scale_columns,
        index_residualize_meta=index_residualize_meta,
        residualize_label=args.index_residual,
        train_idx=train_idx,
        test_idx=test_idx,
        X_train=_clip_arr(X_scaled),
        y_train=df_fit.loc[train_idx, 'future_return'].values.astype(np.float64),
        X_test=X_test,
        y_test=y_test,
        df_test=df_test_part,
        train_before=args.train_before,
        test_years=test_years,
    )


def fit_score_one(
    params: dict,
    data: GridFitData,
    *,
    seed: int,
) -> dict:
    xgb_kw = {
        'objective': 'reg:squarederror',
        'random_state': seed,
        'n_jobs': 1,
        **params,
    }
    model = xgb.XGBRegressor(**xgb_kw)
    t0 = time.perf_counter()
    model.fit(data.X_train, data.y_train, verbose=False)
    elapsed = time.perf_counter() - t0

    pred_train = model.predict(data.X_train)
    train_ic, train_icir, train_days = spearman_ic_metrics(
        pred_train, data.df_train_ic, data.y_train
    )

    if len(data.X_test) > 0:
        pred_test = model.predict(data.X_test)
        test_ic, test_icir, test_days = spearman_ic_metrics(
            pred_test, data.df_test, data.y_test
        )
    else:
        test_ic, test_icir, test_days = np.nan, np.nan, 0

    row = {**params}
    row['train_ic'] = train_ic
    row['train_icir'] = train_icir
    row['train_days'] = train_days
    row['test_ic'] = test_ic
    row['test_icir'] = test_icir
    row['test_days'] = test_days
    row['fit_seconds'] = round(elapsed, 2)
    return row


def refit_full_and_save(
    best_params: dict,
    data: PreparedData,
    args,
    cache_dir: str,
    base_dir: str,
) -> None:
    """2020-2024 全量拟合并保存模型。"""
    train_years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
    df_train = data.df_full[
        (data.df_full['dt'] < pd.Timestamp(args.train_before))
        & (pd.to_datetime(data.df_full['dt']).dt.year.isin(train_years))
    ].copy()
    idx = data.X_full.index.intersection(df_train.index)
    idx = idx.intersection(df_train['future_return'].dropna().index)
    dt_train = df_train.loc[idx, 'dt']
    X_scaled, gscale = _scale_matrix(
        data.X_full.loc[idx], dt_train, data.valid_exprs, fit_global_from_X=data.X_full.loc[idx]
    )
    X_fit = np.clip(np.nan_to_num(X_scaled.values, nan=0.0), -5.0, 5.0)
    y_fit = df_train.loc[idx, 'future_return'].values.astype(np.float64)

    fit_params = {k: v for k, v in best_params.items() if k != 'best_iteration'}
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=args.seed,
        n_jobs=-1,
        **fit_params,
    )
    model.fit(X_fit, y_fit, verbose=False)
    print(f"\n[refit] 全量训练完成: {len(idx)} 行, 参数 {fit_params}")
    save_xgb_news_cache(
        base_dir=base_dir,
        cache_dir=cache_dir,
        X_aligned=data.X_full,
        df=data.df_full,
        model=model,
        valid_exprs=data.valid_exprs,
        feature_columns=data.feature_columns,
        global_scale_columns=gscale,
        train_before=args.train_before,
        index_residualize_meta=data.index_residualize_meta,
        residualize_label=data.residualize_label,
        xgb_params=fit_params,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='新闻情感 XGBoost 网格搜索')
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--sentiment-csv', type=str, default=None)
    parser.add_argument('--alpha-dir', type=str, default=None)
    parser.add_argument('--alpha-list', type=str, default=None)
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--out-dir', type=str, default=None,
                        help='结果目录，默认 cache-dir 或 factor_cache_news_xgb')
    parser.add_argument('--train-before', type=str, default='2025-01-01')
    parser.add_argument('--train-years', type=str, default='2020,2021,2022,2023,2024')
    parser.add_argument('--test-years', type=str, default='2025,2026',
                        help='测试集年份，用于 test_ic 选优（默认 2025,2026）')
    parser.add_argument('--workers', type=int, default=16, help='特征工程并行数')
    parser.add_argument(
        '--jobs',
        type=int,
        default=None,
        help='网格并行进程数，每个 combo 一进程；默认 min(组合数, CPU核数)',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-mad', action='store_true')
    parser.add_argument('--mad-k', type=float, default=3.0)
    parser.add_argument('--macro-industry-interact', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--index-residual', action='store_true')
    parser.add_argument('--no-index-beta-feature', action='store_true')
    parser.add_argument('--index-excel', type=str, default=None)
    parser.add_argument('--index-residual-min-obs', type=int, default=2)
    parser.add_argument('--quick', action='store_true', help='小网格（约 12 组）')
    parser.add_argument('--max-combos', type=int, default=None, help='最多尝试组合数（随机子集）')
    parser.add_argument('--metric', type=str, default='test_ic',
                        choices=['test_ic', 'test_icir', 'train_ic', 'train_icir'],
                        help='选优主指标，默认测试集 IC')
    parser.add_argument('--refit-full', action='store_true',
                        help='用最优参数在 2020-2024 全量重训并保存 xgb 模型')
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS_XGB)
    out_dir = args.out_dir or cache_dir
    os.makedirs(out_dir, exist_ok=True)
    args.cache_dir = cache_dir

    print("=" * 60)
    print("新闻情感 XGBoost Grid Search")
    print("=" * 60)
    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    print(f"  选优指标: {args.metric}（测试年 {test_years}，无验证集）")

    param_list = default_param_grid(quick=args.quick)
    if args.max_combos and len(param_list) > args.max_combos:
        rng = random.Random(args.seed)
        param_list = rng.sample(param_list, args.max_combos)
    n_combos = len(param_list)
    n_cpu = cpu_count() or 4
    n_jobs = args.jobs if args.jobs is not None else min(n_combos, n_cpu)
    n_jobs = max(1, min(n_jobs, n_combos))
    print(f"\n[2/3] 网格组合数: {n_combos}，并行进程: {n_jobs}")

    data = prepare_data(args)
    fit_data = grid_fit_data_from_prepared(data)
    results: list[dict] = []
    t_start = time.perf_counter()
    tasks = list(enumerate(param_list, 1))

    def _print_row(done: int, row: dict) -> None:
        tic = row['test_ic']
        test_ic_s = f"{tic:.4f}" if np.isfinite(tic) else "nan"
        print(
            f"  [{done}/{n_combos}] test_ic={test_ic_s} train_ic={row['train_ic']:.4f} "
            f"depth={row['max_depth']} n_est={row['n_estimators']} "
            f"regλ={row['reg_lambda']} lr={row['learning_rate']} "
            f"min_child={row['min_child_weight']}"
        )

    if n_jobs == 1:
        for i, params in tasks:
            row = fit_score_one(params, fit_data, seed=args.seed)
            results.append(row)
            _print_row(i, row)
    else:
        with Pool(
            processes=n_jobs,
            initializer=_init_grid_worker,
            initargs=(fit_data, args.seed),
        ) as pool:
            done = 0
            for combo_idx, row in pool.imap_unordered(_fit_combo_worker, tasks, chunksize=1):
                results.append(row)
                done += 1
                _print_row(done, row)

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(args.metric, ascending=False, na_position='last')
    csv_path = os.path.join(out_dir, 'xgb_gridsearch_results.csv')
    df_res.to_csv(csv_path, index=False, encoding='utf-8-sig')

    best = df_res.iloc[0].to_dict()
    best_params = {
        k: best[k]
        for k in param_list[0].keys()
        if k in best and pd.notna(best[k])
    }
    for k in ('n_estimators', 'max_depth', 'min_child_weight'):
        if k in best_params:
            best_params[k] = int(best_params[k])
    for k in ('reg_lambda', 'reg_alpha', 'learning_rate', 'subsample', 'colsample_bytree', 'gamma'):
        if k in best_params:
            best_params[k] = float(best_params[k])

    best_path = os.path.join(out_dir, 'xgb_gridsearch_best.json')
    payload = {
        'metric': args.metric,
        'train_years': args.train_years,
        'test_years': args.test_years,
        'best_test_ic': float(best.get('test_ic', np.nan)),
        'best_test_icir': float(best.get('test_icir', np.nan)),
        'best_train_ic': float(best.get('train_ic', np.nan)),
        'best_train_icir': float(best.get('train_icir', np.nan)),
        'best_params': best_params,
        'n_combos': n_combos,
        'n_jobs': n_jobs,
        'elapsed_seconds': round(time.perf_counter() - t_start, 1),
    }
    with open(best_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n[3/3] Grid Search 完成")
    print(f"  总耗时: {payload['elapsed_seconds']}s")
    print(f"  结果表: {csv_path}")
    print(f"  最优参数: {best_path}")
    print(f"  Top1 {args.metric}={best.get(args.metric):.4f}")
    print("  将 best_params 写入 factor_train_news_sentiment_xgb 对应 CLI 后重训即可")

    if args.refit_full:
        refit_full_and_save(best_params, data, args, cache_dir, base_dir)

    print("=" * 60)


if __name__ == '__main__':
    main()
