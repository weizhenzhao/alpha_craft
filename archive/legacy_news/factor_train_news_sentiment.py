#!/usr/bin/env python3
"""
因子训练 + 新闻情感三特征（参考 factor_train_raw.py）。

与 factor_train_raw 流程一致，差异：
  1. 样本以新闻情感面板 (sentiment_panel_all.csv) 为准，仅保留有新闻覆盖的 (代码, 交易日)
  2. 默认用原始次日收益作训练/预测标签；可选 --index-residual 改为指数残差标签
  3. 默认另估计每股 b1 并作为特征「指数残差b1」（标签仍为原始收益）
  4. 额外加入：情感得分、行业情感得分；指数/宏观不进因子 X（择时见 overlay）
  5. 默认 2020~2024-12 训练、2025~2026 测试评估

示例：
  python3 factor_gen/factor_train_news_sentiment.py --workers 16
  python3 factor_gen/factor_train_news_sentiment.py --train-years 2020,2021,2022,2023,2024 --test-years 2025,2026
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
from multiprocessing import Pool

try:
    from .factor_train_raw import (
        ALPHA_LOAD_FROM_CSV,
        FACTOR_CACHE_DIR,
        _clip_X_by_mad,
        _filter_unbuyable,
        _init_neutralize_worker,
        _neutralize_one_col,
        add_extra_factors,
        load_alpha_values_from_csv,
        load_unbuyable_stocks,
        save_factor_cache,
        residualize_future_return_against_index,
        add_index_beta_factors,
        global_scale_alpha_cols,
        INDEX_BETA_EXPR_NAMES,
    )
    from .factor_calculate import load_and_prepare_data, compute_future_return
    from .industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log
    from .stock_data import stock_data_path
except ImportError:
    _PKG = os.path.dirname(os.path.abspath(__file__))
    if _PKG not in sys.path:
        sys.path.insert(0, _PKG)
    from factor_train_raw import (
        ALPHA_LOAD_FROM_CSV,
        FACTOR_CACHE_DIR,
        _clip_X_by_mad,
        _filter_unbuyable,
        _init_neutralize_worker,
        _neutralize_one_col,
        add_extra_factors,
        load_alpha_values_from_csv,
        load_unbuyable_stocks,
        save_factor_cache,
        residualize_future_return_against_index,
        add_index_beta_factors,
        global_scale_alpha_cols,
        INDEX_BETA_EXPR_NAMES,
    )
    from factor_calculate import load_and_prepare_data, compute_future_return
    from industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log
    from stock_data import stock_data_path

NEWS_SENTIMENT_NAMES = ('情感得分', '行业情感得分')
NEWS_SENTIMENT_NEUTRALIZE_NAMES = ('情感得分',)
MACRO_INDUSTRY_INTERACT_NAME = '宏观×行业情感偏离'
FACTOR_CACHE_NEWS = 'factor_cache_news'


def news_global_scale_alpha_cols(valid_exprs: list) -> list:
    """全样本标准化列：指数残差 b1。"""
    return global_scale_alpha_cols(valid_exprs)


def load_sentiment_panel(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if '交易日' not in df.columns:
        raise ValueError(f"情感面板缺少「交易日」列: {path}")
    df['交易日'] = pd.to_datetime(df['交易日'], errors='coerce').dt.normalize()
    df['代码'] = df['代码'].astype(str)
    for col in NEWS_SENTIMENT_NAMES:
        if col not in df.columns:
            raise ValueError(f"情感面板缺少「{col}」列: {path}")
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    return df.drop_duplicates(['代码', '交易日'], keep='last')


def filter_df_by_news_panel(df: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """仅保留新闻面板中出现的 (代码, dt)。"""
    keys = panel[['代码', '交易日']].rename(columns={'交易日': 'dt'})
    out = df.copy()
    out['dt'] = pd.to_datetime(out['dt'], errors='coerce').dt.normalize()
    out['代码'] = out['代码'].astype(str)
    merged = out.merge(keys, on=['代码', 'dt'], how='inner')
    return merged.sort_values(['代码', 'dt'])


def add_news_sentiment_factors(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, list]:
    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1
    p = panel.rename(columns={'交易日': 'dt'})
    merged = df[['dt', '代码']].merge(
        p[['dt', '代码', *NEWS_SENTIMENT_NAMES]],
        on=['dt', '代码'],
        how='left',
    )
    X = X.copy()
    for i, name in enumerate(NEWS_SENTIMENT_NAMES):
        col = f'alpha_{next_idx + i}'
        X[col] = merged[name].fillna(0.0).values.astype(float)
        valid_exprs = valid_exprs + [(next_idx + i, name)]
    return X, valid_exprs


def add_macro_industry_interaction_factors(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, list]:
    """
    宏观情感 × 行业情感偏离。
    行业情感偏离 = 行业情感得分 - 当日全样本行业中位数（同行业同日常数，偏离在行业间不同）。
    """
    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1
    p = panel.rename(columns={'交易日': 'dt'})
    merged = df[['dt', '代码']].merge(
        p[['dt', '代码', '行业情感得分', '宏观情感得分']],
        on=['dt', '代码'],
        how='left',
    )
    ind = pd.to_numeric(merged['行业情感得分'], errors='coerce').fillna(0.0)
    macro = pd.to_numeric(merged['宏观情感得分'], errors='coerce').fillna(0.0)
    ind_med = merged.assign(_ind=ind).groupby('dt')['_ind'].transform('median')
    ind_dev = ind - ind_med
    interact = macro * ind_dev
    col = f'alpha_{next_idx}'
    X = X.copy()
    X[col] = interact.values.astype(float)
    valid_exprs = valid_exprs + [(next_idx, MACRO_INDUSTRY_INTERACT_NAME)]
    return X, valid_exprs


def neutralize_news_sentiment_columns(
    df_work: pd.DataFrame,
    X_full: pd.DataFrame,
    valid_exprs: list,
) -> list[str]:
    """对指定新闻情感列做行业 + 市值对数中性化（与 Alphas 相同方法）。"""
    neutralized: list[str] = []
    for i, name in valid_exprs:
        if name not in NEWS_SENTIMENT_NEUTRALIZE_NAMES:
            continue
        col = f'alpha_{i}'
        if col not in X_full.columns:
            continue
        df_work['_val'] = X_full[col].values
        n1 = neutralize_by_industry(df_work, '_val', '行业类型', 'dt')
        df_work['_val'] = n1.values
        n2 = neutralize_by_mcap_log(df_work, '_val', '总市值(万元)', 'dt')
        X_full[col] = n2.values
        neutralized.append(col)
    return neutralized


def _scale_matrix(
    X: pd.DataFrame,
    dt_series: pd.Series,
    valid_exprs: list,
    *,
    global_scale_columns: dict | None = None,
    fit_global_from_X: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """按 factor_train_raw 规则标准化；global 列可传入已有参数或从 fit_global_from_X 估计。"""
    STD_FLOOR_MAX = 0.01
    STD_FLOOR_MIN = 1e-12
    market_cols = [c for c in news_global_scale_alpha_cols(valid_exprs) if c in X.columns]
    cs_cols = [c for c in X.columns if c not in market_cols]
    global_scale_columns = dict(global_scale_columns or {})
    X_scaled = pd.DataFrame(index=X.index, columns=X.columns, dtype=np.float64)

    for c in market_cols:
        if c in global_scale_columns:
            m = global_scale_columns[c]['mean']
            s = global_scale_columns[c]['std']
        else:
            src = fit_global_from_X if fit_global_from_X is not None else X
            v = src[c].astype(np.float64)
            m = float(v.mean())
            s = float(v.std())
            if not np.isfinite(s) or s == 0:
                s = 1.0
            global_scale_columns[c] = {'mean': m, 'std': s}
        X_scaled[c] = ((X[c].astype(np.float64) - m) / s).values

    if cs_cols:
        X_tmp = X[cs_cols].copy().astype(float)
        X_tmp['_dt'] = pd.to_datetime(dt_series).values
        mean_by_dt = X_tmp.groupby('_dt')[cs_cols].mean().replace([np.inf, -np.inf], np.nan).fillna(0)
        std_by_dt = X_tmp.groupby('_dt')[cs_cols].std().replace(0, 1).replace(np.nan, 1)
        std_by_dt = std_by_dt.replace([np.inf, -np.inf], np.nan).fillna(1)
        std_floor = np.maximum(STD_FLOOR_MIN, np.minimum(STD_FLOOR_MAX, std_by_dt.values))
        std_by_dt = pd.DataFrame(
            np.maximum(std_by_dt.values, std_floor),
            index=std_by_dt.index,
            columns=std_by_dt.columns,
        ).clip(upper=1e10)
        mean_arr = mean_by_dt.reindex(dt_series.values).values.astype(np.float64)
        std_arr = std_by_dt.reindex(dt_series.values).values.astype(np.float64)
        std_arr = np.where(np.isfinite(std_arr) & (np.abs(std_arr) >= STD_FLOOR_MIN), std_arr, 1.0)
        X_scaled[cs_cols] = (X[cs_cols].values.astype(np.float64) - mean_arr) / std_arr

    return X_scaled.astype(np.float64).fillna(0), global_scale_columns


def _eval_ic(df_part: pd.DataFrame, fused: np.ndarray, y: np.ndarray, label: str) -> None:
    ic_df = df_part[['dt', '代码']].copy()
    ic_df['fused'] = fused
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
        print(f"  {label}: 无有效 IC")
        return
    mean_ic = float(np.mean(daily_ics))
    std_ic = float(np.std(daily_ics)) if len(daily_ics) > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 0 else 0.0
    print(f"  {label}: IC={mean_ic:.4f}, ICIR={icir:.4f}, 样本={len(ic_df)}, 交易日={len(daily_ics)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description='因子训练 + 新闻情感三特征（样本以新闻面板为准）'
    )
    parser.add_argument('--data-csv', type=str, default=None, help='行情 CSV 路径')
    parser.add_argument('--sentiment-csv', type=str, default=None, help='sentiment_panel_all.csv')
    parser.add_argument('--alpha-dir', type=str, default=None, help='Alphas191 因子 CSV 目录')
    parser.add_argument('--alpha-list', type=str, default=None, help='逗号分隔 alpha 列表')
    parser.add_argument('--cache-dir', type=str, default=None, help='缓存目录')
    parser.add_argument('--train-before', type=str, default='2025-01-01',
                        help='训练截止日期（不含），默认 2025-01-01 即用到 2024-12')
    parser.add_argument('--train-years', type=str, default='2020,2021,2022,2023,2024',
                        help='训练年份，逗号分隔')
    parser.add_argument('--test-years', type=str, default='2025,2026', help='测试年份，逗号分隔')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--no-mad', action='store_true')
    parser.add_argument('--mad-k', type=float, default=3.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--macro-industry-interact',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='加入 宏观×行业情感偏离（需面板含宏观情感；默认关闭）',
    )
    parser.add_argument(
        '--index-residual',
        action='store_true',
        help='训练标签改为指数残差收益（默认：原始次日收益）',
    )
    parser.add_argument(
        '--no-index-beta-feature',
        action='store_true',
        help='不加入 指数残差b1 回归特征',
    )
    parser.add_argument('--index-excel', type=str, default=None)
    parser.add_argument('--index-residual-min-obs', type=int, default=2)
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS)
    data_csv = args.data_csv or stock_data_path(base_dir)
    sentiment_csv = args.sentiment_csv or os.path.join(
        base_dir, 'cls_news', 'data', 'sentiment_panel_all.csv'
    )
    alpha_dir = args.alpha_dir or os.path.join(base_dir, 'alphas', 'Alphas191', '2026')

    print("=" * 60)
    print("因子训练 + 新闻情感（2020~2024 训练 / 2025~2026 测试）")
    print("=" * 60)
    print(f"  训练标签: {'指数残差次日收益' if args.index_residual else '原始次日收益'}")
    print(f"  指数残差b1 特征: {'否' if args.no_index_beta_feature else '是'}")

    print("\n[1/6] 加载行情与新闻情感面板...")
    panel = load_sentiment_panel(sentiment_csv)
    print(f"  新闻面板: {len(panel)} 行, {panel['代码'].nunique()} 只股票")
    print(f"  日期: {panel['交易日'].min().date()} ~ {panel['交易日'].max().date()}")

    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt'])
    df_full['future_return'] = compute_future_return(df_full)
    n_all = len(df_full)
    df_full = filter_df_by_news_panel(df_full, panel)
    print(f"  行情对齐新闻样本: {len(df_full)} 行（全量 {n_all} 行的 {100 * len(df_full) / max(n_all, 1):.2f}%）")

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
        print(
            f"  每股独立 (b0,b1): {index_residualize_meta['n_stocks']} 只, "
            f"训练回归成功={index_residualize_meta['n_stocks_fitted']}, "
            f"样本不足置零={index_residualize_meta['n_stocks_zero_beta_fallback']}; "
            f"beta1 均值={index_residualize_meta['beta1_mean']:.4f}, "
            f"中位数={index_residualize_meta['beta1_median']:.4f}"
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

    test_years = [int(y.strip()) for y in args.test_years.split(',') if y.strip()]
    df_train = df_full[df_full['dt'] < pd.Timestamp(args.train_before)].copy()
    if train_years:
        df_train = df_train[pd.to_datetime(df_train['dt']).dt.year.isin(train_years)]
    train_desc = f"年份 {train_years}" if train_years else "全部"
    if args.train_before:
        train_desc += f", dt < {args.train_before}"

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
            neutralized = neutralize_by_industry(df_work, '_val', '行业类型', 'dt')
            df_work['_val'] = neutralized.values
            neutralized = neutralize_by_mcap_log(df_work, '_val', '总市值(万元)', 'dt')
            X_full[col] = neutralized.values
    else:
        tasks = [(col, X_full[col].values.copy()) for col in cols]
        with Pool(processes=n_neutral_workers, initializer=_init_neutralize_worker, initargs=(df_work, args.seed)) as pool:
            results = pool.map(_neutralize_one_col, tasks)
        for col, values in results:
            X_full[col] = values

    X_full, valid_exprs = add_extra_factors(df_full, X_full, valid_exprs, base_dir)
    X_full, valid_exprs = add_news_sentiment_factors(df_full, X_full, valid_exprs, panel)
    if args.macro_industry_interact:
        if '宏观情感得分' not in panel.columns:
            print('  警告: 面板无宏观情感得分，跳过宏观×行业情感偏离')
        else:
            X_full, valid_exprs = add_macro_industry_interaction_factors(
                df_full, X_full, valid_exprs, panel
            )
            print(f"  已加入交互因子: {MACRO_INDUSTRY_INTERACT_NAME}")
    sent_neutral_cols = neutralize_news_sentiment_columns(df_work, X_full, valid_exprs)
    if index_residualize_meta:
        betas_file = index_residualize_meta.get('betas_file', 'index_residualize_betas.csv')
        betas_path = os.path.join(cache_dir, betas_file)
        if os.path.exists(betas_path):
            betas_df = pd.read_csv(betas_path, encoding='utf-8-sig')
            X_full, valid_exprs = add_index_beta_factors(df_full, X_full, valid_exprs, betas_df)
            print(f"  已加入指数回归系数因子: {INDEX_BETA_EXPR_NAMES[0]}（训练集全样本标准化，不做行业/市值中性化）")
    print(f"  已加入新闻情感因子: {list(NEWS_SENTIMENT_NAMES)}")
    if sent_neutral_cols:
        print(f"  行业/市值中性化: {NEWS_SENTIMENT_NEUTRALIZE_NAMES} → {sent_neutral_cols}")
    skip = [n for n in NEWS_SENTIMENT_NAMES if n not in NEWS_SENTIMENT_NEUTRALIZE_NAMES]
    if skip:
        print(f"  不做行业/市值中性化: {skip}")

    print(f"\n[4/6] 线性回归训练（{train_desc}，{len(df_train)} 行）...")
    if unbuyable_map and n_excl:
        print(f"  剔除涨停/停牌: {n_excl} 条")

    common_idx = X_full.index.intersection(df_train.index)
    y_train = df_train.loc[common_idx, 'future_return']
    common_idx = common_idx.intersection(y_train.dropna().index)
    X_train = X_full.loc[common_idx]
    y_aligned = y_train.loc[common_idx]
    if len(common_idx) < 10:
        raise ValueError("训练有效样本不足")

    dt_train = df_train.loc[common_idx, 'dt']
    X_scaled, global_scale_columns = _scale_matrix(
        X_train, dt_train, valid_exprs, fit_global_from_X=X_train
    )
    market_cols = news_global_scale_alpha_cols(valid_exprs)
    if market_cols:
        print(f"  全样本标准化列: {market_cols}")

    X_with_const = np.column_stack([np.ones(len(X_scaled)), X_scaled.values])
    coef, *_ = np.linalg.lstsq(X_with_const, y_aligned.values, rcond=None)
    intercept = float(coef[0])
    coef = coef[1:]
    print(f"  截距: {intercept:.6f}, 系数: {len(coef)} 个")

    fused_train = X_scaled.values @ coef + intercept
    _eval_ic(df_train.loc[common_idx], fused_train, y_aligned.values, f"训练集 {train_desc}")

    if test_years:
        print(f"\n[5/6] 测试集评估（年份 {test_years}）...")
        df_test = df_full[pd.to_datetime(df_full['dt']).dt.year.isin(test_years)].copy()
        test_idx = X_full.index.intersection(df_test.index)
        test_idx = test_idx.intersection(df_test['future_return'].dropna().index)
        if len(test_idx) < 10:
            print("  测试样本不足，跳过")
        else:
            X_test = X_full.loc[test_idx]
            y_test = df_test.loc[test_idx, 'future_return']
            dt_test = df_test.loc[test_idx, 'dt']
            X_test_scaled, _ = _scale_matrix(
                X_test, dt_test, valid_exprs, global_scale_columns=global_scale_columns
            )
            fused_test = X_test_scaled.values @ coef + intercept
            _eval_ic(df_test.loc[test_idx], fused_test, y_test.values, f"测试集 {test_years}")

            extra_news_names = set(NEWS_SENTIMENT_NAMES) | {MACRO_INDUSTRY_INTERACT_NAME} | set(INDEX_BETA_EXPR_NAMES)
            news_coef_idx = [i for i, (_, name) in enumerate(valid_exprs) if name in extra_news_names]
            if news_coef_idx:
                print("  新闻/交互/beta 系数:")
                for j in news_coef_idx:
                    print(f"    {valid_exprs[j][1]} (alpha_{valid_exprs[j][0]}): {coef[j]:.6f}")

    print(f"\n[6/6] 保存到 {cache_dir} ...")
    save_factor_cache(
        base_dir=base_dir,
        X_aligned=X_full,
        df=df_full,
        coef=coef,
        intercept=intercept,
        valid_exprs=valid_exprs,
        train_before=args.train_before,
        cache_dir=cache_dir,
        scale_mode='daily_cross_section',
        global_scale_columns=global_scale_columns if global_scale_columns else None,
        index_residualize_meta=index_residualize_meta,
    )
    print("\n" + "=" * 60)
    print("完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
