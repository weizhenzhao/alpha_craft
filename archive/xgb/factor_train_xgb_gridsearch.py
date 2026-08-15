#!/usr/bin/env python3
"""
主因子 XGBoost 超参网格搜索（特征工程与 factor_train_xgb 一致）。

设计：
  - 特征工程（加载、中性化、extra/index_market 因子、MAD）只做一次
  - 训练年（默认 2017-2023）拟合，测试年（默认 2024）算 OOS 日均 Spearman IC 选优
  - 标准化只用训练集统计量，测试集套用，无泄漏
  - --refit-full 用最优参数在 训练年+测试年 全量重训，保存到 factor_cache_xgb/xgb_model.json

示例：
  python3 factor_gen/factor_train_xgb_gridsearch.py --quick --workers 16
  python3 factor_gen/factor_train_xgb_gridsearch.py --max-combos 80
  python3 factor_gen/factor_train_xgb_gridsearch.py --refit-full --train-years 2017,2018,2019,2020,2021,2022,2023 --test-years 2024

网格训练默认 GPU 串行（每组参数顺序拟合，不启多进程，避免 GPU 争用）。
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
from multiprocessing import Pool

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("请安装 xgboost: pip install xgboost") from e

try:
    from .factor_train_raw import (
        ALPHA_LOAD_FROM_CSV,
        _clip_X_by_mad,
        _filter_unbuyable,
        _init_neutralize_worker,
        _neutralize_one_col,
        default_alpha_dir,
        filter_intraday_alpha_names,
        load_and_prepare_data,
        add_extra_factors,
        add_index_market_factors,
        load_alpha_values_from_csv,
        load_unbuyable_stocks,
        model_training_columns,
    )
    from .factor_train_xgb import FACTOR_CACHE_XGB, save_xgb_cache, scale_features_xgb
    from .factor_calculate import compute_future_return
    from .industry_neutralize import (
        get_industry_for_df,
        get_industry_categories,
        neutralize_by_industry,
        neutralize_by_mcap_log,
    )
    from .stock_data import stock_data_path
except ImportError:
    _PKG = os.path.dirname(os.path.abspath(__file__))
    if _PKG not in sys.path:
        sys.path.insert(0, _PKG)
    from factor_train_raw import (
        ALPHA_LOAD_FROM_CSV,
        _clip_X_by_mad,
        _filter_unbuyable,
        _init_neutralize_worker,
        _neutralize_one_col,
        default_alpha_dir,
        filter_intraday_alpha_names,
        load_and_prepare_data,
        add_extra_factors,
        add_index_market_factors,
        load_alpha_values_from_csv,
        load_unbuyable_stocks,
        model_training_columns,
    )
    from factor_train_xgb import FACTOR_CACHE_XGB, save_xgb_cache, scale_features_xgb
    from factor_calculate import compute_future_return
    from industry_neutralize import (
        get_industry_for_df,
        get_industry_categories,
        neutralize_by_industry,
        neutralize_by_mcap_log,
    )
    from stock_data import stock_data_path


@dataclass
class GridFitData:
    """网格搜索拟合/评测用数组。"""
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    df_train_ic: pd.DataFrame
    df_test: pd.DataFrame
    # 早停 eval_set（None 表示关闭早停，按原逻辑硬跑满 n_estimators）
    X_val: np.ndarray = None
    y_val: np.ndarray = None
    early_stopping_rounds: int = 0


def resolve_xgb_device() -> str:
    """探测 XGBoost 是否可用 GPU；失败则回退 CPU。"""
    try:
        probe = xgb.XGBRegressor(
            objective='reg:squarederror',
            tree_method='hist',
            device='cuda',
            n_estimators=1,
            max_depth=1,
        )
        probe.fit(np.array([[0.0], [1.0]], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32), verbose=False)
        return 'cuda'
    except Exception as e:
        print(f"  GPU 不可用({e})，网格搜索将使用 CPU")
        return 'cpu'


def spearman_ic_metrics(
    pred: np.ndarray,
    df_part: pd.DataFrame,
    y: np.ndarray,
) -> tuple[float, float, int]:
    """返回 (mean_ic, icir, n_days)：每日横截面 Spearman IC 的均值/IR。"""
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


def default_param_grid(quick: bool = False, expanded: bool = False) -> list[dict]:
    """聚焦过拟合问题：n_estimators、depth、正则化为主轴。"""
    if quick:
        grid = {
            'max_depth': [4, 5],
            'n_estimators': [100, 250],
            'learning_rate': [0.05],
            'reg_lambda': [1.0, 10.0],
            'subsample': [0.7],
            'colsample_bytree': [0.7],
            'min_child_weight': [10],
            'gamma': [0.0],
        }
    elif expanded:
        # 扩大版：补齐旧网格盲区（subsample/colsample/reg_alpha/低学习率/更深/更强正则）。
        # 全笛卡尔积约 13824 组，务必配合 --max-combos 抽样控制时长。
        grid = {
            'max_depth': [3, 4, 5, 6],
            'n_estimators': [150, 250, 400, 600],
            'learning_rate': [0.03, 0.05, 0.1],
            'reg_lambda': [1.0, 5.0, 10.0, 20.0],
            'reg_alpha': [0.0, 1.0],
            'subsample': [0.6, 0.7, 0.8],
            'colsample_bytree': [0.7, 0.8],
            'min_child_weight': [5, 10, 50, 100],
            # gamma 单位 = 目标函数 RMSE；标准化次日收益的分裂增益仅 ~0.001 量级，
            # 故 gamma=1/5 会让树无法分裂 → 预测常数 → IC=NaN。合理尺度在 1e-3 量级。
            'gamma': [0.0, 0.001, 0.01],
        }
    else:
        grid = {
            'max_depth': [3, 4, 5],
            'n_estimators': [80, 150, 250, 400],
            'learning_rate': [0.05, 0.1],
            'reg_lambda': [1.0, 5.0, 10.0],
            'subsample': [0.7],
            'colsample_bytree': [0.7],
            'min_child_weight': [10, 50],
            'gamma': [0.0, 1.0],
        }
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


@dataclass
class PreparedData:
    X_full: pd.DataFrame
    df_full: pd.DataFrame
    valid_exprs: list
    feature_columns: list
    train_idx: pd.Index
    test_idx: pd.Index
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    df_train_ic: pd.DataFrame
    df_test: pd.DataFrame
    X_mean: pd.Series
    X_std: pd.Series
    # 早停专用验证集（从训练年抠出，不参与拟合；test_years 完全不碰 → 选优无泄漏）
    X_val: np.ndarray = None
    y_val: np.ndarray = None
    df_val_ic: pd.DataFrame = None
    early_stopping_rounds: int = 0


def prepare_data(args) -> PreparedData:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_csv = args.data_csv or stock_data_path(base_dir)
    alpha_dirs = args.alpha_dir or default_alpha_dir(base_dir)
    train_years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    # 早停：从 train_years 抠出 val_years 做 eval_set，fit 用剩余年份；test_years 不碰
    early_on = bool(getattr(args, 'early_stop', False))
    val_years = []
    if early_on:
        val_years = [int(y.strip()) for y in args.early_stop_years.split(',') if y.strip()]
        fit_years = [y for y in train_years if y not in val_years]
        if not fit_years:
            raise ValueError(f"早停 val_years {val_years} 把 train_years {train_years} 全占完，无拟合年份")
        if not val_years:
            raise ValueError("--early-stop 开启但 --early-stop-years 为空")
        print(f"  [早停] fit 年份 {fit_years} | eval(早停) 年份 {val_years} | 选优 test 年份 {test_years}")
    else:
        fit_years = train_years

    print("\n[1/3] 加载数据与特征（仅一次）...")
    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt'])
    df_full['future_return'] = compute_future_return(df_full)
    print(f"  全量数据: {len(df_full)} 行")

    if args.alpha_list:
        alpha_names = filter_intraday_alpha_names(
            [a.strip() for a in args.alpha_list.split(',') if a.strip()]
        )
    else:
        alpha_names = filter_intraday_alpha_names(list(ALPHA_LOAD_FROM_CSV))
    if not os.path.isdir(alpha_dirs.split(',')[0]):
        raise FileNotFoundError(f"因子目录不存在: {alpha_dirs}")
    X_full, valid_exprs = load_alpha_values_from_csv(alpha_dirs, alpha_names, df_full)
    if not valid_exprs:
        raise ValueError("无有效因子加载成功")
    print(f"  成功加载 {len(valid_exprs)} 个因子")
    cols = [f'alpha_{i}' for i, _ in valid_exprs]
    X_full = X_full[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_full = X_full.clip(-1e10, 1e10)

    # 训练区间（用于 unbuyable 过滤、MAD、标准化）
    df_fit = df_full[
        (df_full['dt'] < pd.Timestamp(args.train_before))
        & (pd.to_datetime(df_full['dt']).dt.year.isin(fit_years))
    ].copy()
    dates_fit = sorted(df_fit['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_fit)
    n_excl = 0
    if unbuyable_map:
        n_before = len(df_fit)
        df_fit = _filter_unbuyable(df_fit, unbuyable_map)
        n_excl = n_before - len(df_fit)
        print(f"  剔除涨停/停牌: {len(unbuyable_map)} 天共 {n_excl} 条")

    # MAD（与 factor_train_xgb 一致：用全量 df 做 MAD 截断）
    if not args.no_mad:
        X_full = _clip_X_by_mad(X_full, df_full, cols, k=args.mad_k)
        print(f"  MAD 异常值截断 (k={args.mad_k}): 已对 {len(cols)} 个因子裁剪")

    # 行业 + 市值中性化（与 factor_train_xgb 一致：用全量 df_work）
    print("  行业中性化、市值对数中性化...")
    df_work = df_full[['dt', '代码']].copy()
    df_work['行业类型'] = get_industry_for_df(df_work, base_dir)
    if '总市值(万元)' in df_full.columns:
        df_work['总市值(万元)'] = pd.to_numeric(df_full['总市值(万元)'], errors='coerce').fillna(0).values
    else:
        df_work['总市值(万元)'] = 0.0
    n_neutral_workers = min(args.workers or 4, len(cols), os.cpu_count() or 4)
    if n_neutral_workers <= 1:
        for col in cols:
            df_work['_val'] = X_full[col].values
            df_work['_val'] = neutralize_by_industry(df_work, '_val', '行业类型', 'dt').values
            df_work['_val'] = neutralize_by_mcap_log(df_work, '_val', '总市值(万元)', 'dt').values
            X_full[col] = df_work['_val'].values
    else:
        tasks = [(col, X_full[col].values.copy()) for col in cols]
        with Pool(processes=n_neutral_workers, initializer=_init_neutralize_worker, initargs=(df_work,)) as pool:
            for col, values in pool.map(_neutralize_one_col, tasks):
                X_full[col] = values

    # 加入额外因子（与 factor_train_xgb 一致，不含行业 one-hot、板块宽表）
    print("  加入额外因子（不含行业 one-hot、板块宽表）...")
    ind_cats = get_industry_categories(base_dir)
    X_full, valid_exprs = add_extra_factors(
        df_full, X_full, valid_exprs, base_dir, industry_categories=ind_cats,
        include_sector_breadth=False,
    )
    X_full, valid_exprs = add_index_market_factors(
        df_full, X_full, valid_exprs, base_dir, excel_path=getattr(args, 'index_excel', None)
    )
    if not args.no_mad:
        name_to_col = {name: f'alpha_{idx}' for idx, name in valid_exprs}
        mad_cols = [name_to_col.get(n) for n in ('净利润', '营业收入', '净资产') if name_to_col.get(n) and name_to_col.get(n) in X_full.columns]
        if mad_cols:
            X_full = _clip_X_by_mad(X_full, df_full, mad_cols, k=args.mad_k)
            print(f"  MAD（净利润、营业收入、净资产，k={args.mad_k}）: 已裁剪")

    feature_columns = model_training_columns(list(X_full.columns), valid_exprs)
    print(f"  网格搜索模型特征: {len(feature_columns)} 列（不含行业 one-hot、板块宽表）")
    df_full['行业类型'] = df_work['行业类型'].astype(str).values

    # 训练集索引（已剔除 unbuyable）
    train_idx = X_full.index.intersection(df_fit.index)
    train_idx = train_idx.intersection(df_fit.loc[train_idx, 'future_return'].dropna().index)

    # 标准化：非板块列用训练集 mean/std；板块宽表 rolling20（全时间轴，无泄漏）
    dt_full = df_full.loc[X_full.index, 'dt']
    X_train_scaled, X_mean, X_std, rolling_cols = scale_features_xgb(
        X_full, dt_full, valid_exprs, train_idx, fit_global=True, model_columns=feature_columns,
    )
    if rolling_cols:
        try:
            from factor_train_raw import market_regime_alpha_cols
        except ImportError:
            from factor_gen.factor_train_raw import market_regime_alpha_cols
        n_regime = len([c for c in rolling_cols if c in market_regime_alpha_cols(valid_exprs)])
        msg = (
            f"  标准化: 全样本 {len(feature_columns) - len(rolling_cols)} 列 "
            f"+ rolling20 {len(rolling_cols)} 列"
        )
        if n_regime:
            msg += f"（市场 regime {n_regime}）"
        print(msg)
    X_train = np.clip(np.nan_to_num(X_train_scaled.values.astype(np.float64), nan=0.0), -1e6, 1e6)
    y_train = df_fit.loc[train_idx, 'future_return'].values.astype(np.float64)
    df_train_ic = df_fit.loc[train_idx, ['dt', '代码']].copy()

    print(f"  训练样本: {len(train_idx)} 行（年份 {fit_years}）")
    print(f"  特征数: {len(feature_columns)}")

    # 测试集（OOS）：套用训练集 global mean/std + 全轴 rolling
    df_test = df_full[pd.to_datetime(df_full['dt']).dt.year.isin(test_years)].copy()
    test_idx = X_full.index.intersection(df_test.index)
    test_idx = test_idx.intersection(df_test['future_return'].dropna().index)
    if len(test_idx) >= 2:
        X_test_scaled, _, _, _ = scale_features_xgb(
            X_full, dt_full, valid_exprs, test_idx,
            X_mean=X_mean, X_std=X_std, fit_global=False, model_columns=feature_columns,
        )
        X_test = np.clip(np.nan_to_num(X_test_scaled.values.astype(np.float64), nan=0.0), -1e6, 1e6)
        y_test = df_test.loc[test_idx, 'future_return'].values.astype(np.float64)
        df_test_part = df_test.loc[test_idx, ['dt', '代码']]
        print(f"  测试样本: {len(test_idx)} 行（年份 {test_years}，OOS 选优用）")
    else:
        X_test = np.empty((0, len(feature_columns)), dtype=np.float64)
        y_test = np.array([], dtype=np.float64)
        df_test_part = pd.DataFrame(columns=['dt', '代码'])
        print(f"  警告: 测试样本不足（年份 {test_years}），test_ic 将为 NaN")

    # 早停验证集：从 train_years 抠出的 val_years，套用训练集标准化参数
    X_val = None
    y_val = np.array([], dtype=np.float64)
    df_val_ic = None
    if early_on:
        df_val = df_full[pd.to_datetime(df_full['dt']).dt.year.isin(val_years)].copy()
        val_idx = X_full.index.intersection(df_val.index)
        val_idx = val_idx.intersection(df_val['future_return'].dropna().index)
        if len(val_idx) >= 2:
            X_val_scaled, _, _, _ = scale_features_xgb(
                X_full, dt_full, valid_exprs, val_idx,
                X_mean=X_mean, X_std=X_std, fit_global=False, model_columns=feature_columns,
            )
            X_val = np.clip(np.nan_to_num(X_val_scaled.values.astype(np.float64), nan=0.0), -1e6, 1e6)
            y_val = df_val.loc[val_idx, 'future_return'].values.astype(np.float64)
            df_val_ic = df_val.loc[val_idx, ['dt', '代码']]
            print(f"  早停验证样本: {len(val_idx)} 行（年份 {val_years}，early-stopping eval_set）")
        else:
            print(f"  警告: 早停验证样本不足（年份 {val_years}），将退化为硬跑满 n_estimators")

    return PreparedData(
        X_full=X_full,
        df_full=df_full,
        valid_exprs=valid_exprs,
        feature_columns=feature_columns,
        train_idx=train_idx,
        test_idx=test_idx,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        df_train_ic=df_train_ic,
        df_test=df_test_part,
        X_mean=X_mean,
        X_std=X_std,
        X_val=X_val,
        y_val=y_val,
        df_val_ic=df_val_ic,
        early_stopping_rounds=int(getattr(args, 'early_stopping_rounds', 30)) if early_on else 0,
    )


def fit_score_one(params: dict, data: GridFitData, *, seed: int, device: str = 'cuda') -> dict:
    esr = int(getattr(data, 'early_stopping_rounds', 0) or 0)
    early_on = esr > 0 and data.X_val is not None and len(data.X_val) > 0
    xgb_kw = {
        'objective': 'reg:squarederror',
        'tree_method': 'hist',
        'device': device,
        'random_state': seed,
        'n_jobs': -1 if device == 'cuda' else 1,
        **params,
    }
    if early_on:
        # xgboost 3.x: early_stopping_rounds 走构造器（fit 不接受），需配 eval_metric
        xgb_kw['early_stopping_rounds'] = esr
        xgb_kw['eval_metric'] = 'rmse'
    model = xgb.XGBRegressor(**xgb_kw)
    t0 = time.perf_counter()
    if early_on:
        # 早停：用 val 集（从训练年抠出，与 test_years 无关）做 eval_set，
        # 按 RMSE 不改善 esr 轮即停。n_estimators 此时是上限，best_iteration 为实际树数。
        model.fit(
            data.X_train, data.y_train,
            eval_set=[(data.X_val, data.y_val)],
            verbose=False,
        )
        best_iter = getattr(model, 'best_iteration', None)
        best_iter = int(best_iter) if best_iter is not None else int(params.get('n_estimators', 0))
    else:
        model.fit(data.X_train, data.y_train, verbose=False)
        best_iter = int(params.get('n_estimators', 0))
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

    overfit_gap = (train_ic - test_ic) if (np.isfinite(train_ic) and np.isfinite(test_ic)) else np.nan
    row = {**params}
    row['best_iteration'] = best_iter
    row['train_ic'] = train_ic
    row['train_icir'] = train_icir
    row['train_days'] = train_days
    row['test_ic'] = test_ic
    row['test_icir'] = test_icir
    row['test_days'] = test_days
    row['overfit_gap'] = overfit_gap
    row['fit_seconds'] = round(elapsed, 2)
    return row


def refit_full_and_save(best_params: dict, data: PreparedData, args, cache_dir: str, base_dir: str,
                        best_iteration: int | None = None) -> None:
    """用最优参数在 训练年+测试年 全量重训并保存到 factor_cache_xgb。

    若 best_iteration 给出（早停场景），用它作为最终 n_estimators，不再早停——
    因为早停已经在 grid search 阶段定下了树数，全量重训直接复用即可。
    """
    train_years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    all_years = sorted(set(train_years + test_years))
    df_train = data.df_full[
        (data.df_full['dt'] < pd.Timestamp(args.train_before))
        & (pd.to_datetime(data.df_full['dt']).dt.year.isin(all_years))
    ].copy()
    # 全量重训时也要剔除涨停/停牌（与生产训练一致）
    dates_all = sorted(df_train['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(args.data_csv or stock_data_path(base_dir), dates_all)
    if unbuyable_map:
        df_train = _filter_unbuyable(df_train, unbuyable_map)

    idx = data.X_full.index.intersection(df_train.index)
    idx = idx.intersection(df_train['future_return'].dropna().index)

    # 用全量重新拟合标准化参数（生产口径）
    dt_full = data.df_full.loc[data.X_full.index, 'dt']
    X_scaled, X_mean, X_std, rolling_cols = scale_features_xgb(
        data.X_full, dt_full, data.valid_exprs, idx, fit_global=True, model_columns=data.feature_columns,
    )
    X_fit = np.clip(np.nan_to_num(X_scaled.values.astype(np.float64), nan=0.0), -1e6, 1e6)
    y_fit = df_train.loc[idx, 'future_return'].values.astype(np.float64)

    fit_params = {k: v for k, v in best_params.items() if k != 'best_iteration'}
    # 早停场景：用 grid search 定下的实际树数，不再早停（全量数据上直接训 best_iteration 棵）
    if best_iteration is not None:
        fit_params['n_estimators'] = int(best_iteration)
        print(f"  [refit] 早停复用 best_iteration={best_iteration} 作为 n_estimators")
    # refit 优先 GPU，回退 CPU（与 factor_train_xgb 一致）
    try:
        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            tree_method='hist',
            device='cuda',
            random_state=args.seed,
            n_jobs=-1,
            **fit_params,
        )
        model.fit(X_fit, y_fit, verbose=False)
        print(f"  [refit] 训练设备: GPU (cuda)")
    except Exception as e:
        print(f"  [refit] GPU 失败({e})，回退 CPU")
        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            tree_method='hist',
            device='cpu',
            random_state=args.seed,
            n_jobs=-1,
            **fit_params,
        )
        model.fit(X_fit, y_fit, verbose=False)

    print(f"\n[refit] 全量训练完成: {len(idx)} 行（年份 {all_years}），参数 {fit_params}")

    try:
        from sector_post_filter import SectorPostFilterConfig
    except ImportError:
        from factor_gen.sector_post_filter import SectorPostFilterConfig
    sector_post_filter_cfg = SectorPostFilterConfig(
        window=getattr(args, 'sector_filter_window', 5),
        top_n=getattr(args, 'sector_filter_top_n', 10),
        enabled=getattr(args, 'sector_filter', False) and not getattr(args, 'no_sector_filter', False),
    )

    save_xgb_cache(
        base_dir=base_dir,
        X_aligned=data.X_full,
        df=data.df_full,
        X_mean=X_mean,
        X_std=X_std,
        model=model,
        valid_exprs=data.valid_exprs,
        train_before=args.train_before,
        cache_dir=cache_dir,
        rolling_scale_columns=rolling_cols,
        model_feature_columns=data.feature_columns,
        sector_post_filter=sector_post_filter_cfg.to_dict(),
        xgb_params=fit_params,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='主因子 XGBoost 超参网格搜索')
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--alpha-dir', type=str, default=None,
                        help='因子 CSV 目录，可逗号分隔多个，默认 alphas/Alphas191/2026（不含日内因子）')
    parser.add_argument('--alpha-list', type=str, default=None,
                        help='指定因子名列表，逗号分隔；不指定则用 ALPHA_LOAD_FROM_CSV')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'缓存目录，默认 <项目根>/{FACTOR_CACHE_XGB}')
    parser.add_argument('--out-dir', type=str, default=None,
                        help='结果目录，默认 cache-dir')
    parser.add_argument('--train-before', type=str, default='2025-01-01',
                        help='训练截止日期，默认 2025-01-01')
    parser.add_argument('--train-years', type=str, default='2017,2018,2019,2020,2021,2022,2023',
                        help='网格搜索训练年（拟合用），默认 2017-2023')
    parser.add_argument('--test-years', type=str, default='2024',
                        help='测试年（OOS 选优用），默认 2024')
    parser.add_argument('--early-stop', action='store_true',
                        help='开启早停：从 --train-years 抠出 --early-stop-years 做 eval_set，'
                             'test_years 完全不参与训练/早停，选优无泄漏')
    parser.add_argument('--early-stop-years', type=str, default='2023',
                        help='早停验证年（从 train_years 抠出做 eval_set），默认 2023')
    parser.add_argument('--early-stopping-rounds', type=int, default=30,
                        help='早停耐心轮数（val RMSE 不改善即停），默认 30')
    parser.add_argument('--workers', type=int, default=16, help='特征工程（中性化）并行数')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-mad', action='store_true')
    parser.add_argument('--mad-k', type=float, default=3.0)
    parser.add_argument('--index-excel', type=str, default=None)
    parser.add_argument('--quick', action='store_true', help='小网格（约 8 组，快速试跑）')
    parser.add_argument('--expanded', action='store_true',
                        help='扩大网格（约 13824 组，补齐 subsample/colsample/reg_alpha/低lr/更深/更强正则，'
                             '务必配合 --max-combos 抽样）')
    parser.add_argument('--max-combos', type=int, default=None, help='最多尝试组合数（随机子集）')
    parser.add_argument('--metric', type=str, default='test_ic',
                        choices=['test_ic', 'test_icir', 'train_ic', 'train_icir'],
                        help='选优主指标，默认测试集 OOS IC')
    parser.add_argument('--refit-full', action='store_true',
                        help='用最优参数在 训练年+测试年 全量重训并保存 xgb 模型到 cache')
    parser.add_argument('--sector-filter-window', type=int, default=5,
                        help='预测后板块动量窗口（交易日数，任意正整数），默认 5')
    parser.add_argument('--sector-filter-top-n', type=int, default=10)
    parser.add_argument('--sector-filter', action='store_true',
                        help='启用预测后板块动量筛选（默认关闭）')
    parser.add_argument('--no-sector-filter', action='store_true',
                        help='显式禁用预测后板块动量筛选（默认已关闭，一般无需指定）')
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_XGB)
    out_dir = args.out_dir or cache_dir
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("主因子 XGBoost Grid Search")
    print("=" * 60)
    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    print(f"  选优指标: {args.metric}（OOS 测试年 {test_years}）")
    print(f"  关注：test_ic 随 n_estimators 变化 → 判断 400 是否过多（overfit_gap = train_ic - test_ic）")

    param_list = default_param_grid(quick=args.quick, expanded=args.expanded)
    if args.max_combos and len(param_list) > args.max_combos:
        rng = random.Random(args.seed)
        param_list = rng.sample(param_list, args.max_combos)
    n_combos = len(param_list)
    xgb_device = resolve_xgb_device()
    print(f"\n[2/3] 网格组合数: {n_combos}，训练设备: {xgb_device.upper()}（串行，无多进程）")

    data = prepare_data(args)
    fit_data = GridFitData(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        y_test=data.y_test,
        df_train_ic=data.df_train_ic,
        df_test=data.df_test,
        X_val=data.X_val,
        y_val=data.y_val,
        early_stopping_rounds=data.early_stopping_rounds,
    )
    results: list[dict] = []
    t_start = time.perf_counter()
    tasks = list(enumerate(param_list, 1))

    def _print_row(done: int, row: dict) -> None:
        tic = row['test_ic']
        test_ic_s = f"{tic:.4f}" if np.isfinite(tic) else "nan"
        gap_s = f"{row['overfit_gap']:.4f}" if np.isfinite(row.get('overfit_gap', np.nan)) else "nan"
        ra = row.get('reg_alpha', 0.0)
        ra_s = f" regα={ra}" if 'reg_alpha' in row else ""
        ss = row.get('subsample', 0.7)
        cs = row.get('colsample_bytree', 0.7)
        bi = row.get('best_iteration')
        bi_s = f" best_iter={bi}" if bi is not None and int(bi) != row.get('n_estimators') else ""
        print(
            f"  [{done}/{n_combos}] test_ic={test_ic_s} train_ic={row['train_ic']:.4f} "
            f"gap={gap_s} | depth={row['max_depth']} n_est={row['n_estimators']} "
            f"lr={row['learning_rate']} regλ={row['reg_lambda']}{ra_s} "
            f"min_child={row['min_child_weight']} gamma={row['gamma']} "
            f"sub={ss} col={cs}{bi_s} ({row['fit_seconds']}s)"
        )

    for i, params in tasks:
        row = fit_score_one(params, fit_data, seed=args.seed, device=xgb_device)
        results.append(row)
        _print_row(i, row)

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
    # 早停实际树数（refit 时用，避免再跑一遍早停）
    best_iteration = best.get('best_iteration')
    if best_iteration is not None and pd.notna(best_iteration):
        best_iteration = int(best_iteration)

    best_path = os.path.join(out_dir, 'xgb_gridsearch_best.json')
    payload = {
        'metric': args.metric,
        'train_years': args.train_years,
        'test_years': args.test_years,
        'early_stop': bool(getattr(args, 'early_stop', False)),
        'early_stop_years': getattr(args, 'early_stop_years', None),
        'best_iteration': best_iteration,
        'best_test_ic': float(best.get('test_ic', np.nan)),
        'best_test_icir': float(best.get('test_icir', np.nan)),
        'best_train_ic': float(best.get('train_ic', np.nan)),
        'best_train_icir': float(best.get('train_icir', np.nan)),
        'best_overfit_gap': float(best.get('overfit_gap', np.nan)),
        'best_params': best_params,
        'n_combos': n_combos,
        'xgb_device': xgb_device,
        'elapsed_seconds': round(time.perf_counter() - t_start, 1),
    }
    with open(best_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n[3/3] Grid Search 完成")
    print(f"  总耗时: {payload['elapsed_seconds']}s")
    print(f"  结果表: {csv_path}")
    print(f"  最优参数: {best_path}")
    print(f"  Top1 {args.metric}={best.get(args.metric):.4f}  (train_ic={best.get('train_ic'):.4f}, gap={best.get('overfit_gap'):.4f})")
    if best_iteration is not None:
        print(f"  早停 best_iteration={best_iteration}（refit 将用此树数）")
    print("  结果表按 test_ic 排序，可观察 n_estimators 列：test_ic 是否随树数增加而下降（下降=过多）")

    if args.refit_full:
        refit_full_and_save(best_params, data, args, cache_dir, base_dir, best_iteration=best_iteration)

    print("=" * 60)


if __name__ == '__main__':
    main()
