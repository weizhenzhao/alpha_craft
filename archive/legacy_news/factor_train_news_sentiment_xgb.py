#!/usr/bin/env python3
"""
新闻情感因子训练（XGBoost 回归），流程对齐 factor_train_news_sentiment.py。

差异：线性 lstsq 换为 XGBoost；缓存目录默认 factor_cache_news_xgb；
标准化仍为「全样本列 + 按日横截面」，与新闻线性版一致。

示例：
  python3 -m factor_gen.factor_train_news_sentiment_xgb --workers 16
  python3 -m factor_gen.factor_train_news_sentiment_xgb --cache-dir factor_cache_news_xgb
  # 默认（约 40% 扣费回测版）：2020-2024 全量训练，2025-2026 早停，max_depth=4, n_estimators=80
  # 严谨早停：--val-years 2024 --exclude-val-from-train
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from multiprocessing import Pool

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("请安装 xgboost: pip install xgboost") from e

try:
    from .factor_train_news_sentiment import (
        ALPHA_LOAD_FROM_CSV,
        INDEX_BETA_EXPR_NAMES,
        MACRO_INDUSTRY_INTERACT_NAME,
        NEWS_SENTIMENT_NAMES,
        add_macro_industry_interaction_factors,
        add_news_sentiment_factors,
        filter_df_by_news_panel,
        load_sentiment_panel,
        neutralize_news_sentiment_columns,
        news_global_scale_alpha_cols,
        _clip_X_by_mad,
        _eval_ic,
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
    from factor_train_news_sentiment import (
        ALPHA_LOAD_FROM_CSV,
        INDEX_BETA_EXPR_NAMES,
        MACRO_INDUSTRY_INTERACT_NAME,
        NEWS_SENTIMENT_NAMES,
        add_macro_industry_interaction_factors,
        add_news_sentiment_factors,
        filter_df_by_news_panel,
        load_sentiment_panel,
        neutralize_news_sentiment_columns,
        news_global_scale_alpha_cols,
        _clip_X_by_mad,
        _eval_ic,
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

FACTOR_CACHE_NEWS_XGB = 'factor_cache_news_xgb'


def save_xgb_news_cache(
    *,
    base_dir: str,
    cache_dir: str,
    X_aligned: pd.DataFrame,
    df: pd.DataFrame,
    model: xgb.XGBRegressor,
    valid_exprs: list,
    feature_columns: list[str],
    global_scale_columns: dict,
    train_before: str | None,
    index_residualize_meta: dict | None,
    residualize_label: bool,
    xgb_params: dict,
) -> None:
    os.makedirs(cache_dir, exist_ok=True)

    idx = X_aligned.index.intersection(df.index)
    meta = df.loc[idx, ['dt', '代码']].copy()
    factor_df = meta.join(X_aligned.loc[idx], how='left')
    if 'future_return' in df.columns:
        factor_df['future_return'] = df.loc[idx, 'future_return'].values
    if 'future_return_raw' in df.columns:
        factor_df['future_return_raw'] = df.loc[idx, 'future_return_raw'].values

    factor_path = os.path.join(cache_dir, 'factor_values.parquet')
    try:
        factor_df.to_parquet(factor_path, index=False)
    except Exception:
        factor_path = os.path.join(cache_dir, 'factor_values.csv')
        factor_df.to_csv(factor_path, index=False, encoding='utf-8-sig')
    print(f"  因子值已保存: {factor_path} ({len(factor_df)} 行, {len(feature_columns)} 个因子)")

    gcols = news_global_scale_alpha_cols(valid_exprs)
    means, stds = [], []
    for c in feature_columns:
        if c in global_scale_columns:
            means.append(float(global_scale_columns[c]['mean']))
            stds.append(float(global_scale_columns[c]['std']))
        else:
            means.append(0.0)
            stds.append(1.0)
    pd.DataFrame({'column': feature_columns, 'mean': means, 'std': stds}).to_csv(
        os.path.join(cache_dir, 'scaling_params.csv'), index=False, encoding='utf-8-sig'
    )

    meta_path = os.path.join(cache_dir, 'xgb_model_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'model_type': 'xgboost',
                'scale_mode': 'daily_cross_section',
                'global_scale_columns': global_scale_columns,
                'feature_columns': feature_columns,
                'train_before': train_before,
                'residualize_label': residualize_label,
                'xgb_params': xgb_params,
                'index_residualize': index_residualize_meta,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"  XGB 元数据已保存: {meta_path}")

    xgb_path = os.path.join(cache_dir, 'xgb_model.json')
    model.save_model(xgb_path)
    print(f"  XGBoost 模型已保存: {xgb_path}")

    expr_path = os.path.join(cache_dir, 'alpha_expressions.json')
    with open(expr_path, 'w', encoding='utf-8') as f:
        json.dump(
            [{'alpha_idx': i, 'expression': expr} for i, expr in valid_exprs],
            f,
            ensure_ascii=False,
            indent=2,
        )

    imp = model.feature_importances_
    pd.DataFrame({
        'alpha_idx': [i for i, _ in valid_exprs],
        'expression': [expr for _, expr in valid_exprs],
        'importance': imp.tolist(),
    }).to_csv(
        os.path.join(cache_dir, 'xgb_feature_importance.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    print(f"  特征重要性已保存: xgb_feature_importance.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description='新闻情感因子训练（XGBoost，样本以新闻面板为准）'
    )
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--sentiment-csv', type=str, default=None)
    parser.add_argument('--alpha-dir', type=str, default=None)
    parser.add_argument('--alpha-list', type=str, default=None)
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--train-before', type=str, default='2025-01-01')
    parser.add_argument('--train-years', type=str, default='2020,2021,2022,2023,2024')
    parser.add_argument('--test-years', type=str, default='2025,2026',
                        help='测试集 IC；未指定 --val-years 时也用作早停验证集')
    parser.add_argument(
        '--val-years',
        type=str,
        default=None,
        help='早停验证年份（训练窗内，如 2024）；默认不设，则用 test-years 早停',
    )
    parser.add_argument(
        '--exclude-val-from-train',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='与 --val-years 同用：拟合时剔除验证年（如 2020-2023 训 + 2024 验）',
    )
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--no-mad', action='store_true')
    parser.add_argument('--mad-k', type=float, default=3.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--macro-industry-interact', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--index-residual', action='store_true')
    parser.add_argument('--no-index-beta-feature', action='store_true')
    parser.add_argument('--index-excel', type=str, default=None)
    parser.add_argument('--index-residual-min-obs', type=int, default=2)
    parser.add_argument('--n-estimators', type=int, default=80,
                        help='树数量上限，默认 80')
    parser.add_argument('--max-depth', type=int, default=4,
                        help='树深度，默认 4')
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--reg-lambda', type=float, default=10.0,
                        help='L2 正则 reg_lambda，默认 10')
    parser.add_argument('--reg-alpha', type=float, default=1.0,
                        help='L1 正则 reg_alpha，默认 1')
    parser.add_argument('--min-child-weight', type=int, default=1,
                        help='min_child_weight，默认 1')
    parser.add_argument('--gamma', type=float, default=0.0,
                        help='gamma，默认 0')
    parser.add_argument('--subsample', type=float, default=0.8)
    parser.add_argument('--colsample-bytree', type=float, default=0.8)
    parser.add_argument('--early-stopping-rounds', type=int, default=30,
                        help='早停；未设 val-years 时在 test-years 上早停，0 关闭')
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS_XGB)
    data_csv = args.data_csv or stock_data_path(base_dir)
    sentiment_csv = args.sentiment_csv or os.path.join(
        base_dir, 'cls_news', 'data', 'sentiment_panel_all.csv'
    )
    alpha_dir = args.alpha_dir or os.path.join(base_dir, 'alphas', 'Alphas191', '2026')

    print("=" * 60)
    print("新闻情感因子训练（XGBoost / 2020~2024 训 / 2025~2026 测）")
    print("=" * 60)
    print(f"  训练标签: {'指数残差次日收益' if args.index_residual else '原始次日收益'}")
    print(f"  指数残差b1 特征: {'否' if args.no_index_beta_feature else '是'}")
    print(f"  缓存目录: {cache_dir}")
    val_years = (
        [int(y.strip()) for y in args.val_years.split(',') if y.strip()]
        if args.val_years else []
    )
    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    es_years = val_years if val_years else test_years
    if args.early_stopping_rounds > 0 and es_years:
        es_src = 'val-years' if val_years else 'test-years（默认）'
        print(f"  早停验证: {es_years}（来源 {es_src}，exclude_val_from_train={args.exclude_val_from_train}）")
    print(f"  测试评测年份: {test_years}")

    print("\n[1/6] 加载行情与新闻情感面板...")
    panel = load_sentiment_panel(sentiment_csv)
    print(f"  新闻面板: {len(panel)} 行, {panel['代码'].nunique()} 只股票")

    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt'])
    df_full['future_return'] = compute_future_return(df_full)
    n_all = len(df_full)
    df_full = filter_df_by_news_panel(df_full, panel)
    print(f"  行情对齐新闻样本: {len(df_full)} 行（全量 {100 * len(df_full) / max(n_all, 1):.2f}%）")

    train_years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
    index_residualize_meta = None
    need_index_betas = args.index_residual or not args.no_index_beta_feature
    if need_index_betas:
        train_mask = df_full['dt'] < pd.Timestamp(args.train_before)
        if train_years:
            train_mask &= pd.to_datetime(df_full['dt']).dt.year.isin(train_years)
        label_desc = '指数残差' if args.index_residual else '原始'
        print(f"\n[1b/6] 估计每股指数 beta（训练标签: {label_desc}次日收益）...")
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
        if not args.index_residual:
            print("  future_return 保持原始次日收益（未做残差替换）")

    alpha_names = (
        [x.strip() for x in args.alpha_list.split(',') if x.strip()]
        if args.alpha_list else ALPHA_LOAD_FROM_CSV
    )
    print(f"\n[2/6] 从 {alpha_dir} 加载 {len(alpha_names)} 个 alpha 因子...")
    X_full, valid_exprs = load_alpha_values_from_csv(alpha_dir, alpha_names, df_full)
    if not valid_exprs:
        raise ValueError("无有效因子加载成功")
    cols = [f'alpha_{i}' for i, _ in valid_exprs]
    X_full = X_full[cols].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1e10, 1e10)

    df_train = df_full[df_full['dt'] < pd.Timestamp(args.train_before)].copy()
    if train_years:
        df_train = df_train[pd.to_datetime(df_train['dt']).dt.year.isin(train_years)]
    fit_years = train_years
    if (
        args.exclude_val_from_train
        and val_years
        and args.early_stopping_rounds > 0
        and fit_years
    ):
        fit_years = [y for y in fit_years if y not in val_years]
        if fit_years:
            df_train = df_train[pd.to_datetime(df_train['dt']).dt.year.isin(fit_years)]
    train_desc = f"拟合年份 {fit_years}" if fit_years else "全部"
    if args.train_before:
        train_desc += f", dt < {args.train_before}"
    if args.exclude_val_from_train and val_years and args.early_stopping_rounds > 0:
        train_desc += f"（已剔除验证年 {val_years}）"

    dates_train = sorted(df_train['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_train)
    n_excl = 0
    if unbuyable_map:
        n_before = len(df_train)
        df_train = _filter_unbuyable(df_train, unbuyable_map)
        n_excl = n_before - len(df_train)

    if not args.no_mad:
        X_full = _clip_X_by_mad(X_full, df_full, cols, k=args.mad_k, n_workers=args.workers)
        print(f"  MAD 截断 (k={args.mad_k}): {len(cols)} 个 alpha 因子")

    print("\n[3/6] 行业/市值中性化 + 额外因子 + 新闻情感...")
    n_neutral_workers = min(args.workers or 4, len(cols), os.cpu_count() or 4)
    df_work = df_full[['dt', '代码']].copy()
    df_work['行业类型'] = get_industry_for_df(df_work, base_dir)
    if '总市值(万元)' in df_full.columns:
        df_work['总市值(万元)'] = pd.to_numeric(df_full['总市值(万元)'], errors='coerce').fillna(0).values
    else:
        df_work['总市值(万元)'] = 0.0
    if n_neutral_workers <= 1:
        for col in cols:
            df_work['_val'] = X_full[col].values
            df_work['_val'] = neutralize_by_industry(df_work, '_val', '行业类型', 'dt').values
            df_work['_val'] = neutralize_by_mcap_log(df_work, '_val', '总市值(万元)', 'dt').values
            X_full[col] = df_work['_val'].values
    else:
        tasks = [(col, X_full[col].values.copy()) for col in cols]
        with Pool(processes=n_neutral_workers, initializer=_init_neutralize_worker, initargs=(df_work, args.seed)) as pool:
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
            cache_dir,
            index_residualize_meta.get('betas_file', 'index_residualize_betas.csv'),
        )
        if os.path.exists(betas_path):
            betas_df = pd.read_csv(betas_path, encoding='utf-8-sig')
            X_full, valid_exprs = add_index_beta_factors(df_full, X_full, valid_exprs, betas_df)
            print(f"  已加入特征: {INDEX_BETA_EXPR_NAMES[0]}")

    feature_columns = list(X_full.columns)
    print(f"  已加入新闻情感: {list(NEWS_SENTIMENT_NAMES)}，总特征数 {len(feature_columns)}")

    print(f"\n[4/6] XGBoost 训练（{train_desc}，{len(df_train)} 行）...")
    if unbuyable_map and n_excl:
        print(f"  剔除涨停/停牌: {n_excl} 条")

    common_idx = X_full.index.intersection(df_train.index)
    y_train = df_train.loc[common_idx, 'future_return']
    common_idx = common_idx.intersection(y_train.dropna().index)
    if len(common_idx) < 10:
        raise ValueError("训练有效样本不足")

    dt_train = df_train.loc[common_idx, 'dt']
    X_train = X_full.loc[common_idx]
    y_aligned = y_train.loc[common_idx]
    X_scaled, global_scale_columns = _scale_matrix(X_train, dt_train, valid_exprs, fit_global_from_X=X_train)
    market_cols = news_global_scale_alpha_cols(valid_exprs)
    if market_cols:
        print(f"  全样本标准化列: {market_cols}")

    X_fit = X_scaled.values.astype(np.float64)
    X_fit = np.clip(np.nan_to_num(X_fit, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    y_fit = y_aligned.values.astype(np.float64)

    eval_set = None
    if args.early_stopping_rounds > 0 and es_years:
        if val_years:
            df_val = df_full[
                (pd.to_datetime(df_full['dt']).dt.year.isin(val_years))
                & (df_full['dt'] < pd.Timestamp(args.train_before))
            ].copy()
            es_label = f'年份 {val_years}（训练窗内）'
        else:
            df_val = df_full[pd.to_datetime(df_full['dt']).dt.year.isin(es_years)].copy()
            es_label = f'年份 {es_years}（test-years，与回测区间一致）'
        val_idx = X_full.index.intersection(df_val.index)
        val_idx = val_idx.intersection(df_val['future_return'].dropna().index)
        if len(val_idx) >= 50:
            X_val_scaled, _ = _scale_matrix(
                X_full.loc[val_idx],
                df_val.loc[val_idx, 'dt'],
                valid_exprs,
                global_scale_columns=global_scale_columns,
            )
            X_eval = np.clip(np.nan_to_num(X_val_scaled.values, nan=0.0), -5.0, 5.0)
            y_eval = df_val.loc[val_idx, 'future_return'].values
            eval_set = [(X_eval, y_eval)]
            print(f"  早停验证集: {es_label}，{len(val_idx)} 行")
        else:
            print(f"  警告: 早停验证样本不足（{es_years}），早停未启用")

    xgb_kw = dict(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        reg_lambda=args.reg_lambda,
        reg_alpha=args.reg_alpha,
        min_child_weight=args.min_child_weight,
        gamma=args.gamma,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        objective='reg:squarederror',
        random_state=args.seed,
        n_jobs=-1,
    )
    if eval_set:
        xgb_kw['early_stopping_rounds'] = args.early_stopping_rounds
    model = xgb.XGBRegressor(**xgb_kw)

    fit_kw = {'verbose': False}
    if eval_set:
        fit_kw['eval_set'] = eval_set
    model.fit(X_fit, y_fit, **fit_kw)
    print(
        f"  XGB: n_estimators<={args.n_estimators}, max_depth={args.max_depth}, "
        f"lr={args.learning_rate}, reg_lambda={args.reg_lambda}, reg_alpha={args.reg_alpha}, "
        f"min_child_weight={args.min_child_weight}, gamma={args.gamma}"
    )
    best_iter = getattr(model, 'best_iteration', None)
    if best_iter is not None:
        print(f"  早停最佳迭代: {best_iter}（实际树数 {best_iter + 1}）")
        xgb_kw['best_iteration'] = int(best_iter)

    fused_train = model.predict(X_fit)
    _eval_ic(df_train.loc[common_idx], fused_train, y_fit, f"训练集 {train_desc}")

    if test_years:
        print(f"\n[5/6] 测试集评估（年份 {test_years}）...")
        df_test = df_full[pd.to_datetime(df_full['dt']).dt.year.isin(test_years)].copy()
        test_idx = X_full.index.intersection(df_test.index)
        test_idx = test_idx.intersection(df_test['future_return'].dropna().index)
        if len(test_idx) < 10:
            print("  测试样本不足，跳过")
        else:
            X_test_scaled, _ = _scale_matrix(
                X_full.loc[test_idx],
                df_test.loc[test_idx, 'dt'],
                valid_exprs,
                global_scale_columns=global_scale_columns,
            )
            X_te = np.clip(np.nan_to_num(X_test_scaled.values, nan=0.0), -5.0, 5.0)
            fused_test = model.predict(X_te)
            _eval_ic(
                df_test.loc[test_idx],
                fused_test,
                df_test.loc[test_idx, 'future_return'].values,
                f"测试集 {test_years}",
            )
            top_imp = pd.DataFrame({
                'expression': [e for _, e in valid_exprs],
                'importance': model.feature_importances_,
            }).sort_values('importance', ascending=False).head(15)
            print("  特征重要性 Top15:")
            for _, row in top_imp.iterrows():
                print(f"    {row['expression']}: {row['importance']:.4f}")

    print(f"\n[6/6] 保存到 {cache_dir} ...")
    save_xgb_news_cache(
        base_dir=base_dir,
        cache_dir=cache_dir,
        X_aligned=X_full,
        df=df_full,
        model=model,
        valid_exprs=valid_exprs,
        feature_columns=feature_columns,
        global_scale_columns=global_scale_columns,
        train_before=args.train_before,
        index_residualize_meta=index_residualize_meta,
        residualize_label=args.index_residual,
        xgb_params=xgb_kw,
    )
    print("\n" + "=" * 60)
    print("完成（预测请使用 factor_predict_news_sentiment_xgb）")
    print("=" * 60)


if __name__ == '__main__':
    main()
