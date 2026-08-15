#!/usr/bin/env python3
"""
因子训练（XGBoost 回归）：与 factor_train_raw 相同流程，仅将线性回归替换为 XGBoost。
保存到 factor_cache_xgb（独立于线性模型的 factor_cache），模型文件为 xgb_model.json。

python3 factor_train_xgb.py --workers 16 --train-before 2026-01-01
python3 factor_train_xgb.py --workers 16 --train-years 2020,2021,2022,2023,2024,2025

默认数据源: data/csi800_jq_stock_daily.csv (聚宽 jq)
"""

FACTOR_CACHE_XGB = 'factor_cache_xgb'

# 网格搜索最优超参（factor_train_xgb_gridsearch OOS test_ic 选优）
XGB_DEFAULT_PARAMS = {
    'max_depth': 5,
    'n_estimators': 400,
    'learning_rate': 0.05,
    'reg_lambda': 10.0,
    'reg_alpha': 1.0,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'min_child_weight': 100,
    'gamma': 0.001,
}

import os
import json
import argparse
import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError:
    raise ImportError("请安装 xgboost: pip install xgboost")

# 从 factor_train_raw 复用全部逻辑
from factor_train_raw import (
    ALPHA_LOAD_FROM_CSV,
    ROLLING_SCALE_MIN_PERIODS,
    ROLLING_SCALE_WINDOW,
    _clip_X_by_mad,
    _filter_unbuyable,
    _init_neutralize_worker,
    _neutralize_one_col,
    apply_rolling_scale_columns,
    default_alpha_dir,
    filter_intraday_alpha_names,
    load_and_prepare_data,
    load_index_data,
    add_extra_factors,
    add_index_market_factors,
    load_alpha_values_from_csv,
    load_unbuyable_stocks,
    model_training_columns,
    rolling_scale_alpha_cols,
    market_regime_alpha_cols,
    per_stock_rolling_alpha_cols,
)
try:
    from .factor_calculate import compute_future_return
except ImportError:
    from factor_calculate import compute_future_return
from industry_neutralize import (
    get_industry_for_df,
    get_industry_categories,
    neutralize_by_industry,
    neutralize_by_mcap_log,
)
from stock_data import stock_data_path
from multiprocessing import Pool


def scale_features_xgb(
    X_full: pd.DataFrame,
    dt_series: pd.Series,
    valid_exprs: list,
    row_idx: pd.Index,
    *,
    X_mean: pd.Series | None = None,
    X_std: pd.Series | None = None,
    fit_global: bool = True,
    model_columns: list | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str], list[str]]:
    """
    XGB 特征标准化：市场 regime/板块宽表 rolling20；按股票 rolling z-score 列直接用原值；其余列全样本 mean/std。
    model_columns: 若指定，仅对这些列做缩放（板块宽表默认应已排除）。
    返回 (X_out, full_mean, full_std, rolling_cols, per_stock_rolling_cols)
    """
    work_cols = list(model_columns) if model_columns is not None else list(X_full.columns)
    X_work = X_full[work_cols]
    rolling_cols = [c for c in rolling_scale_alpha_cols(valid_exprs) if c in X_work.columns]
    per_stock_roll_cols = [c for c in per_stock_rolling_alpha_cols(valid_exprs) if c in X_work.columns]
    global_cols = [c for c in X_work.columns if c not in rolling_cols and c not in per_stock_roll_cols]

    roll_scaled = apply_rolling_scale_columns(
        X_work[rolling_cols] if rolling_cols else pd.DataFrame(index=X_work.index),
        rolling_cols,
        dt_series,
        window=ROLLING_SCALE_WINDOW,
        min_periods=ROLLING_SCALE_MIN_PERIODS,
    )

    X_out = X_work.loc[row_idx].copy().astype(np.float64)
    if rolling_cols:
        X_out[rolling_cols] = roll_scaled.loc[row_idx, rolling_cols].values
    # 按股票 rolling z-score 列：直接用原值（已在 add_extra_factors 里标准化）
    # per_stock_roll_cols 不需要额外处理，保留原值

    if fit_global:
        g = X_work.loc[row_idx, global_cols]
        g_mean = g.mean().replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1e10, 1e10)
        g_std = g.std().replace(0, 1).replace(np.nan, 1).clip(1e-10, 1e10)
    else:
        g_mean = X_mean.reindex(global_cols).fillna(0)
        g_std = X_std.reindex(global_cols).replace(0, 1).fillna(1).clip(1e-10, 1e10)

    for c in global_cols:
        m = float(g_mean[c])
        s = float(g_std[c])
        if not np.isfinite(s) or s == 0:
            s = 1.0
        X_out[c] = (X_out[c] - m) / s

    full_mean = pd.Series(0.0, index=work_cols)
    full_std = pd.Series(1.0, index=work_cols)
    for c in global_cols:
        full_mean[c] = g_mean[c]
        full_std[c] = g_std[c]

    return X_out.fillna(0), full_mean, full_std, rolling_cols, per_stock_roll_cols


def save_xgb_cache(
    base_dir: str,
    X_aligned: pd.DataFrame,
    df: pd.DataFrame,
    X_mean: pd.Series,
    X_std: pd.Series,
    model: xgb.XGBRegressor,
    valid_exprs: list,
    train_before: str = None,
    cache_dir: str = None,
    rolling_scale_columns: list | None = None,
    model_feature_columns: list | None = None,
    sector_post_filter: dict | None = None,
    sector_breadth_columns: list | None = None,
    xgb_params: dict | None = None,
    per_stock_rolling_columns: list | None = None,
):
    """将因子值、标准化参数、XGBoost 模型保存到 factor_cache_xgb。"""
    if cache_dir is None:
        cache_dir = os.path.join(base_dir, FACTOR_CACHE_XGB)
    os.makedirs(cache_dir, exist_ok=True)

    # 因子值
    idx = X_aligned.index.intersection(df.index)
    if 'dt' in df.columns and '代码' in df.columns:
        meta = df.loc[idx, ['dt', '代码']].copy()
    else:
        meta = pd.DataFrame(index=idx)
    factor_df = meta.join(X_aligned.loc[idx], how='left')
    if 'future_return' in df.columns:
        factor_df['future_return'] = df.loc[idx, 'future_return'].values
    if '行业类型' in df.columns:
        factor_df['行业类型'] = df.loc[idx, '行业类型'].astype(str).values
    factor_path = os.path.join(cache_dir, 'factor_values.parquet')
    try:
        factor_df.to_parquet(factor_path, index=False)
    except Exception:
        factor_path = os.path.join(cache_dir, 'factor_values.csv')
        factor_df.to_csv(factor_path, index=False, encoding='utf-8-sig')
    last_dt = df['dt'].max() if 'dt' in df.columns else None
    n_last_day = len(factor_df[factor_df['dt'] == last_dt]) if last_dt is not None else 0
    print(f"  因子值已保存: {factor_path} ({len(factor_df)} 行, {len(X_aligned.columns)} 个因子)")
    if last_dt is not None and n_last_day > 0:
        print(f"  含最后一天 {last_dt.date()} 共 {n_last_day} 条（future_return 为 NaN，供预测使用）")

    # 标准化参数
    scale_df = pd.DataFrame({
        'column': X_mean.index.tolist(),
        'mean': X_mean.values.tolist(),
        'std': X_std.values.tolist(),
    })
    scale_path = os.path.join(cache_dir, 'scaling_params.csv')
    scale_df.to_csv(scale_path, index=False, encoding='utf-8-sig')
    print(f"  标准化参数已保存: {scale_path}")

    # XGBoost 模型
    xgb_path = os.path.join(cache_dir, 'xgb_model.json')
    model.save_model(xgb_path)
    print(f"  XGBoost 模型已保存: {xgb_path}")

    # 因子表达式
    expr_list = [{'alpha_idx': i, 'expression': expr} for i, expr in valid_exprs]
    expr_path = os.path.join(cache_dir, 'alpha_expressions.json')
    with open(expr_path, 'w', encoding='utf-8') as f:
        json.dump(expr_list, f, ensure_ascii=False, indent=2)
    print(f"  因子表达式已保存: {expr_path}")

    # 特征重要性（替代 linear_alpha_weights）
    model_cols = model_feature_columns or list(X_mean.index)
    imp = model.feature_importances_
    imp_map = {c: float(v) for c, v in zip(model_cols, imp.tolist())}
    weights_df = pd.DataFrame({
        'alpha_idx': [i for i, _ in valid_exprs],
        'expression': [expr for _, expr in valid_exprs],
        'importance': [imp_map.get(f'alpha_{i}', 0.0) for i, _ in valid_exprs],
        'in_model': [f'alpha_{i}' in model_cols for i, _ in valid_exprs],
    })
    weights_path = os.path.join(cache_dir, 'xgb_feature_importance.csv')
    weights_df.to_csv(weights_path, index=False, encoding='utf-8-sig')
    print(f"  特征重要性已保存: {weights_path}")

    meta = {
        'scale_mode': 'xgb_mixed',
        'model_feature_columns': list(model_cols),
        'rolling_scale_columns': list(rolling_scale_columns or []),
        'rolling_scale_window': ROLLING_SCALE_WINDOW,
        'rolling_scale_min_periods': ROLLING_SCALE_MIN_PERIODS,
    }
    if per_stock_rolling_columns:
        meta['per_stock_rolling_columns'] = list(per_stock_rolling_columns)
    if sector_breadth_columns:
        meta['sector_breadth_columns'] = list(sector_breadth_columns)
    if sector_post_filter:
        meta['sector_post_filter'] = sector_post_filter
    if train_before is not None:
        meta['train_before'] = train_before
    if xgb_params:
        meta['xgb_params'] = xgb_params
    meta_path = os.path.join(cache_dir, 'xgb_model_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if rolling_scale_columns:
        print(
            f"  XGB 元数据已保存: {meta_path} "
            f"(rolling{ROLLING_SCALE_WINDOW} {len(rolling_scale_columns)} 列)"
        )
    else:
        print(f"  XGB 元数据已保存: {meta_path}")


def main():
    parser = argparse.ArgumentParser(
        description='因子训练（XGBoost 回归）：与 factor_train_raw 相同，模型为 XGBoost'
    )
    parser.add_argument('--data-csv', type=str, default=None,
                        help='行情 CSV 路径')
    parser.add_argument('--alpha-dir', type=str, default=None,
                        help='因子 CSV 目录，可逗号分隔多个（按序查找），默认 alphas/Alphas191/2026（不含日内因子）')
    parser.add_argument('--alpha-list', type=str, default=None,
                        help='指定因子名列表，逗号分隔；不指定则用 ALPHA_LOAD_FROM_CSV')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'缓存目录，默认 <项目根>/{FACTOR_CACHE_XGB}')
    parser.add_argument('--train-before', type=str, default=None,
                        help='训练截止日期，如 2026-01-01')
    parser.add_argument('--train-years', type=str, default=None,
                        help='指定训练年份，逗号分隔，如 2020,2021,2022,2023,2024')
    parser.add_argument('--workers', type=int, default=16,
                        help='中性化进程数，默认 16')
    parser.add_argument('--no-mad', action='store_true',
                        help='禁用 MAD 异常值截断')
    parser.add_argument('--mad-k', type=float, default=3.0,
                        help='MAD 截断系数 k：超过 中位数±k×1.4826×MAD 的值裁剪到边界，默认 3.0')
    parser.add_argument('--n-estimators', type=int, default=XGB_DEFAULT_PARAMS['n_estimators'],
                        help=f"XGBoost 树数量，默认 {XGB_DEFAULT_PARAMS['n_estimators']}")
    parser.add_argument('--max-depth', type=int, default=XGB_DEFAULT_PARAMS['max_depth'],
                        help=f"XGBoost 最大深度，默认 {XGB_DEFAULT_PARAMS['max_depth']}")
    parser.add_argument('--learning-rate', type=float, default=XGB_DEFAULT_PARAMS['learning_rate'],
                        help=f"XGBoost 学习率，默认 {XGB_DEFAULT_PARAMS['learning_rate']}")
    parser.add_argument('--reg-lambda', type=float, default=XGB_DEFAULT_PARAMS['reg_lambda'],
                        help=f"XGBoost L2 正则，默认 {XGB_DEFAULT_PARAMS['reg_lambda']}")
    parser.add_argument('--reg-alpha', type=float, default=XGB_DEFAULT_PARAMS['reg_alpha'],
                        help=f"XGBoost L1 正则，默认 {XGB_DEFAULT_PARAMS['reg_alpha']}")
    parser.add_argument('--min-child-weight', type=int, default=XGB_DEFAULT_PARAMS['min_child_weight'],
                        help=f"XGBoost 叶节点最小样本权重和，默认 {XGB_DEFAULT_PARAMS['min_child_weight']}")
    parser.add_argument('--gamma', type=float, default=XGB_DEFAULT_PARAMS['gamma'],
                        help=f"XGBoost 最小分裂损失，默认 {XGB_DEFAULT_PARAMS['gamma']}")
    parser.add_argument('--subsample', type=float, default=XGB_DEFAULT_PARAMS['subsample'],
                        help=f"XGBoost 行采样比例，默认 {XGB_DEFAULT_PARAMS['subsample']}")
    parser.add_argument('--colsample-bytree', type=float, default=XGB_DEFAULT_PARAMS['colsample_bytree'],
                        help=f"XGBoost 列采样比例，默认 {XGB_DEFAULT_PARAMS['colsample_bytree']}")
    parser.add_argument(
        '--sector-filter-window',
        type=int,
        default=5,
        help='预测后板块动量窗口（交易日数，任意正整数），默认 5',
    )
    parser.add_argument(
        '--sector-filter-top-n',
        type=int,
        default=10,
        help='预测后保留动量最高的 N 个板块，默认 10',
    )
    parser.add_argument(
        '--sector-filter',
        action='store_true',
        help='启用预测后板块动量筛选（默认关闭）',
    )
    parser.add_argument(
        '--no-sector-filter',
        action='store_true',
        help='显式禁用预测后板块动量筛选（默认已关闭，一般无需指定）',
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_XGB)
    data_csv = args.data_csv or stock_data_path(base_dir)

    print("=" * 60)
    print("因子训练（XGBoost 回归）")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt'])
    df_full['future_return'] = compute_future_return(df_full)
    print(f"  全量数据: {len(df_full)} 行")

    # 2. 加载因子值
    print(f"\n[2/5] 加载因子值...")
    alpha_dirs = args.alpha_dir or default_alpha_dir(base_dir)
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

    # 训练集
    if args.train_before:
        df_train = df_full[df_full['dt'] < pd.Timestamp(args.train_before)]
        train_desc = f"dt < {args.train_before}"
    else:
        df_train = df_full.copy()
        train_desc = "全部数据"
    if args.train_years:
        years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
        if years:
            df_train = df_train.copy()
            df_train['_year'] = pd.to_datetime(df_train['dt']).dt.year
            df_train = df_train[df_train['_year'].isin(years)].drop(columns=['_year'])
            train_desc = f"年份 {years}" + (f"，且 {train_desc}" if args.train_before else "")
    dates_train = sorted(df_train['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_train)
    if unbuyable_map:
        n_before = len(df_train)
        df_train = _filter_unbuyable(df_train, unbuyable_map)
        n_excl = n_before - len(df_train)

    # MAD
    if not args.no_mad:
        X_full = _clip_X_by_mad(X_full, df_full, cols, k=args.mad_k)
        print(f"  MAD 异常值截断 (k={args.mad_k}): 已对 {len(cols)} 个因子裁剪")
    else:
        print(f"  MAD 异常值截断: 已禁用 (--no-mad)")

    # 行业中性化 + 市值中性化
    n_neutral_workers = min(args.workers or 4, len(cols), os.cpu_count() or 4)
    print(f"  行业中性化、市值对数中性化...")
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
        with Pool(processes=n_neutral_workers, initializer=_init_neutralize_worker, initargs=(df_work,)) as pool:
            results = pool.map(_neutralize_one_col, tasks)
        for col, values in results:
            X_full[col] = values

    # 加入额外因子（不含行业 one-hot、板块宽表）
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
            print(f"  MAD 异常值截断（净利润、营业收入、净资产，k={args.mad_k}）: 已裁剪")

    df_full['行业类型'] = df_work['行业类型'].astype(str).values
    try:
        from sector_post_filter import SectorPostFilterConfig
    except ImportError:
        from factor_gen.sector_post_filter import SectorPostFilterConfig
    model_cols = model_training_columns(list(X_full.columns), valid_exprs)
    sector_post_filter_cfg = SectorPostFilterConfig(
        window=args.sector_filter_window,
        top_n=args.sector_filter_top_n,
        enabled=args.sector_filter and not args.no_sector_filter,
    )
    if sector_post_filter_cfg.enabled:
        print(
            f"  模型特征: {len(model_cols)} 列（不含行业 one-hot、板块宽表）；"
            f"预测后板块筛选 window={sector_post_filter_cfg.window} "
            f"top={sector_post_filter_cfg.top_n}"
        )
    else:
        print(f"  模型特征: {len(model_cols)} 列（不含行业 one-hot、板块宽表）")

    # 4. XGBoost 回归
    print(f"\n[4/5] XGBoost 回归（训练数据: {train_desc}）...")
    if unbuyable_map:
        print(f"  剔除涨停/停牌: {len(unbuyable_map)} 天共 {n_excl} 条")
    common_idx = X_full.index.intersection(df_train.index)
    y_train = df_train.loc[common_idx, 'future_return']
    common_idx = common_idx.intersection(y_train.dropna().index)
    X_train = X_full.loc[common_idx]
    y_aligned = y_train.loc[common_idx]
    if len(common_idx) < 10:
        raise ValueError("有效样本不足")

    dt_full = df_full.loc[X_full.index, 'dt']
    X_scaled, X_mean, X_std, rolling_cols, per_stock_roll_cols = scale_features_xgb(
        X_full, dt_full, valid_exprs, common_idx, fit_global=True, model_columns=model_cols,
    )
    parts = [f"模型 {len(model_cols)} 列"]
    if rolling_cols:
        n_regime = len([c for c in rolling_cols if c in market_regime_alpha_cols(valid_exprs)])
        roll_desc = f"rolling{ROLLING_SCALE_WINDOW} {len(rolling_cols)} 列"
        if n_regime:
            roll_desc += f"（市场 regime {n_regime}）"
        parts.append(roll_desc)
    if per_stock_roll_cols:
        parts.append(f"按股票 rolling {len(per_stock_roll_cols)} 列（直接用原值）")
    print(f"  标准化: {' + '.join(parts)}")
    X_scaled = X_scaled.clip(-1e6, 1e6)

    # 优先用 GPU（tree_method=hist + device=cuda），失败回退 CPU
    try:
        model = xgb.XGBRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            objective='reg:squarederror',
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            min_child_weight=args.min_child_weight,
            reg_lambda=args.reg_lambda,
            reg_alpha=args.reg_alpha,
            gamma=args.gamma,
            tree_method='hist',
            device='cuda',
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_scaled.values, y_aligned.values)
        print(f"  训练设备: GPU (cuda), 树数量: {args.n_estimators}, 最大深度: {args.max_depth}, 学习率: {args.learning_rate}, reg_lambda: {args.reg_lambda}, reg_alpha: {args.reg_alpha}, min_child_weight: {args.min_child_weight}, gamma: {args.gamma}, subsample: {args.subsample}, colsample_bytree: {args.colsample_bytree}")
    except Exception as e:
        print(f"  GPU 训练失败({e})，回退 CPU")
        model = xgb.XGBRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            objective='reg:squarederror',
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            min_child_weight=args.min_child_weight,
            reg_lambda=args.reg_lambda,
            reg_alpha=args.reg_alpha,
            gamma=args.gamma,
            tree_method='hist',
            device='cpu',
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_scaled.values, y_aligned.values)
        print(f"  训练设备: CPU, 树数量: {args.n_estimators}, 最大深度: {args.max_depth}, 学习率: {args.learning_rate}, reg_lambda: {args.reg_lambda}, reg_alpha: {args.reg_alpha}, min_child_weight: {args.min_child_weight}, gamma: {args.gamma}, subsample: {args.subsample}, colsample_bytree: {args.colsample_bytree}")

    # 融合因子 IC
    fused = model.predict(X_scaled.values)
    ic_df = df_train.loc[common_idx, ['dt', '代码']].copy()
    ic_df['fused'] = fused
    ic_df['future_return'] = y_aligned.values
    ic_df = ic_df.dropna(how='any')
    daily_ic_list = []
    for dt, g in ic_df.groupby('dt'):
        if len(g) < 2:
            continue
        ic = g['fused'].corr(g['future_return'], method='spearman')
        if not (np.isnan(ic) or np.isinf(ic)):
            daily_ic_list.append((dt, ic))
    daily_ics = [ic for _, ic in daily_ic_list]
    mean_ic = float(np.mean(daily_ics)) if daily_ics else np.nan
    std_ic = float(np.std(daily_ics)) if len(daily_ics) > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 0 else (0.0 if daily_ics else np.nan)
    print(f"  融合因子 IC (日均 Spearman): {mean_ic:.4f}, ICIR: {icir:.4f}")

    if daily_ic_list:
        ic_by_year = {}
        for dt, ic in daily_ic_list:
            yr = pd.Timestamp(dt).year
            ic_by_year.setdefault(yr, []).append(ic)
        years_sorted = sorted(ic_by_year.keys())
        if years_sorted:
            print("  融合因子 IC 按年份:")
            for yr in years_sorted:
                ics = ic_by_year[yr]
                m = float(np.mean(ics))
                s = float(np.std(ics)) if len(ics) > 1 else 0.0
                ir = (m / s) if s > 0 else (0.0 if ics else np.nan)
                print(f"    {yr}: IC={m:.4f}, ICIR={ir:.4f} (n={len(ics)} 天)")

    # 5. 保存
    print(f"\n[5/5] 保存到 {FACTOR_CACHE_XGB}...")
    save_xgb_cache(
        base_dir=base_dir,
        X_aligned=X_full,
        df=df_full,
        X_mean=X_mean,
        X_std=X_std,
        model=model,
        valid_exprs=valid_exprs,
        train_before=args.train_before,
        cache_dir=cache_dir,
        rolling_scale_columns=rolling_cols,
        model_feature_columns=model_cols,
        sector_post_filter=sector_post_filter_cfg.to_dict(),
        per_stock_rolling_columns=per_stock_roll_cols if per_stock_roll_cols else None,
        xgb_params={
            'max_depth': args.max_depth,
            'n_estimators': args.n_estimators,
            'learning_rate': args.learning_rate,
            'reg_lambda': args.reg_lambda,
            'reg_alpha': args.reg_alpha,
            'subsample': args.subsample,
            'colsample_bytree': args.colsample_bytree,
            'min_child_weight': args.min_child_weight,
            'gamma': args.gamma,
        },
    )
    print("\n" + "=" * 60)
    print("完成（模型保存为 xgb_model.json，预测请使用 factor_predict_xgb）")
    print("=" * 60)


if __name__ == '__main__':
    main()
