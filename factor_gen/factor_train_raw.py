#!/usr/bin/env python3
"""
因子训练原始模块：计算 alpha 因子值、保存因子缓存。
供 factor_train_linear、factor_train 等训练脚本调用。
python3 factor_train_raw.py --workers 16 --train-years 2017,2018,2019,2020,2021,2022,2023,2024 --train-before 2024-12-31
python3 factor_train_raw.py --workers 16 --train-before 2026-01-01
主要函数：
- save_factor_cache: 将因子值、标准化参数、线性回归权重保存到 factor_cache

默认数据源: data/csi800_jq_stock_daily.csv (聚宽 jq)
"""

from __future__ import annotations

import os
import json
import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool
import numpy as np
import pandas as pd

FACTOR_CACHE_DIR = 'factor_cache'

# 中证800 当日全市场相同列：训练集全样本 z-score，不做行业/市值中性化
MARKET_INDEX_EXPR_NAMES: tuple[str, ...] = ()
INDEX_BETA_EXPR_NAMES: tuple[str, ...] = ('指数残差b1',)
MARKET_REGIME_EXPR_NAMES: tuple[str, ...] = ()
# 仍可能存在于旧 factor_cache 列中，但不再生成、不参与训练/预测
EXCLUDED_MODEL_EXPR_NAMES: tuple[str, ...] = (
    '市场波动_20d',
    '市场动量_20d',
    '指数成交量(股)',
    '强势股占比_20d',
    '行业动量_5d',
    '行业动量_20d',
    '涨跌幅(%)',
    '指数残差b1',
)

# 分钟级日内因子（alphas/intraday）前缀，训练/预测均不使用
INTRADAY_EXPR_PREFIX = 'in_'

# 按股票自身 20 日 rolling z-score 的额外因子（不走按日横截面标准化）
# 这些因子在 add_extra_factors 里已经做过按股票 rolling z-score，
# 训练/预测时直接用原值，不再做横截面标准化（避免抹掉"绝对放量程度"信号）
# 注：成交金额(万元) 已移除，此列表暂为空，保留机制供未来使用
PER_STOCK_ROLLING_EXPR_NAMES: tuple[str, ...] = ()


def is_intraday_expr(name: str) -> bool:
    return str(name).startswith(INTRADAY_EXPR_PREFIX)


def filter_intraday_alpha_names(names: list) -> list:
    """去掉 in_* 日内因子名。"""
    kept = [n for n in names if not is_intraday_expr(n)]
    dropped = [n for n in names if is_intraday_expr(n)]
    if dropped:
        preview = ', '.join(dropped[:6])
        suffix = '...' if len(dropped) > 6 else ''
        print(f"  已跳过日内因子 {len(dropped)} 个: {preview}{suffix}")
    return kept


def default_alpha_dir(base_dir: str, universe: str | None = None) -> str:
    import os
    u = universe or os.environ.get("ALPHA_UNIVERSE", "csi800")
    if u == "csi800":
        return os.path.join(base_dir, 'alphas', 'Alphas191', '2026')
    return os.path.join(base_dir, 'alphas', u, '2026')


def market_index_alpha_cols(valid_exprs: list) -> list:
    """返回 valid_exprs 中对应市场指数列的 alpha 列名，如 alpha_91。"""
    return [f'alpha_{i}' for i, name in valid_exprs if name in MARKET_INDEX_EXPR_NAMES]


def index_beta_alpha_cols(valid_exprs: list) -> list:
    """每股指数回归系数 b1 对应的 alpha 列名。"""
    return [f'alpha_{i}' for i, name in valid_exprs if name in INDEX_BETA_EXPR_NAMES]


def global_scale_alpha_cols(valid_exprs: list) -> list:
    """训练集全样本 mean/std 标准化（非按日横截面）：市场指数列 + 指数残差 b1。"""
    names = set(MARKET_INDEX_EXPR_NAMES) | set(INDEX_BETA_EXPR_NAMES)
    return [f'alpha_{i}' for i, name in valid_exprs if name in names]


ROLLING_SCALE_WINDOW = 20
ROLLING_SCALE_MIN_PERIODS = 10
ROLLING_SCALE_STD_FLOOR = 1e-6


def industry_onehot_alpha_cols(valid_exprs: list) -> list[str]:
    """行业类型 one-hot 列（expression 名 行业类型_{cat}）。"""
    return [f'alpha_{i}' for i, name in valid_exprs if name.startswith('行业类型_')]


def industry_onehot_columns_from_name_map(name_map: dict) -> list[str]:
    """从 alpha 列名映射中识别行业 one-hot 列。"""
    return [col for col, expr in name_map.items() if expr.startswith('行业类型_')]


def excluded_model_alpha_cols(valid_exprs: list) -> list[str]:
    """显式排除、不参与模型训练/预测的表达式列（兼容旧 cache 中仍存在的列）。"""
    names = set(EXCLUDED_MODEL_EXPR_NAMES)
    return [
        f'alpha_{i}' for i, name in valid_exprs
        if name in names or is_intraday_expr(name)
    ]


def model_training_columns(all_columns: list, valid_exprs: list) -> list[str]:
    """模型训练/预测使用的特征列（排除行业 one-hot、显式禁用列）。"""
    exclude = set(industry_onehot_alpha_cols(valid_exprs))
    exclude |= set(excluded_model_alpha_cols(valid_exprs))
    return [c for c in all_columns if c not in exclude]


def sector_breadth_alpha_cols(valid_exprs: list) -> list:
    """64 列板块宽表：按日时间序列 rolling z-score，不做按日横截面标准化。"""
    cols: list[str] = []
    for i, name in valid_exprs:
        if name.startswith('板块涨跌幅_') or name.startswith('板块上涨家数占比_'):
            cols.append(f'alpha_{i}')
    return cols


def market_regime_alpha_cols(valid_exprs: list) -> list:
    """全市场同日同值 regime 列：按最近 20 日 rolling mean/std 标准化。"""
    names = set(MARKET_REGIME_EXPR_NAMES)
    return [f'alpha_{i}' for i, name in valid_exprs if name in names]


def rolling_scale_alpha_cols(valid_exprs: list) -> list:
    """需 rolling 时间序列 z-score 的列（板块宽表 + 市场 regime）。"""
    return sector_breadth_alpha_cols(valid_exprs) + market_regime_alpha_cols(valid_exprs)


def per_stock_rolling_alpha_cols(valid_exprs: list) -> list:
    """按股票自身 rolling z-score 的列（如成交金额），训练/预测时跳过横截面标准化。"""
    names = set(PER_STOCK_ROLLING_EXPR_NAMES)
    return [f'alpha_{i}' for i, name in valid_exprs if name in names]


def apply_rolling_scale_columns(
    X: pd.DataFrame,
    cols: list[str],
    dt_series: pd.Series,
    *,
    window: int = ROLLING_SCALE_WINDOW,
    min_periods: int = ROLLING_SCALE_MIN_PERIODS,
    std_floor: float = ROLLING_SCALE_STD_FLOOR,
) -> pd.DataFrame:
    """
    市场级列（同日全股票相同）：按交易日时间序列 rolling mean/std → z-score，再广播回每行。
    与 build_chunxiao_factors 的 rolling20 思路一致，避免按日横截面标准化把常数列归零。
    """
    if not cols:
        return X
    out = X.copy()
    dt_norm = pd.to_datetime(dt_series).dt.normalize()
    days = pd.Index(sorted(dt_norm.unique()))
    for c in cols:
        if c not in out.columns:
            continue
        daily = pd.DataFrame({'dt': dt_norm, 'v': pd.to_numeric(out[c], errors='coerce')})
        daily_s = daily.groupby('dt', sort=True)['v'].mean().reindex(days)
        rm = daily_s.rolling(window, min_periods=min_periods).mean()
        rs = daily_s.rolling(window, min_periods=min_periods).std()
        rs = rs.replace(0, np.nan).fillna(1.0)
        rs = rs.clip(lower=std_floor)
        z_daily = ((daily_s - rm) / rs).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        out[c] = dt_norm.map(z_daily.to_dict()).astype(np.float64).values
    return out


def build_rolling_scale_lookup(
    factor_df: pd.DataFrame,
    cols: list[str],
    *,
    window: int = ROLLING_SCALE_WINDOW,
    min_periods: int = ROLLING_SCALE_MIN_PERIODS,
    std_floor: float = ROLLING_SCALE_STD_FLOOR,
) -> pd.DataFrame:
    """预测用：由完整历史 factor_df 预计算各 dt 的 rolling z-score（列 dt + cols）。"""
    if factor_df.empty or not cols or 'dt' not in factor_df.columns:
        return pd.DataFrame(columns=['dt'] + list(cols))
    stub = factor_df[['dt']].copy()
    for c in cols:
        if c in factor_df.columns:
            stub[c] = factor_df[c].values
        else:
            stub[c] = 0.0
    scaled = apply_rolling_scale_columns(
        stub[cols],
        cols,
        stub['dt'],
        window=window,
        min_periods=min_periods,
        std_floor=std_floor,
    )
    lookup = pd.DataFrame({'dt': pd.to_datetime(stub['dt']).dt.normalize()})
    for c in cols:
        lookup[c] = scaled[c].values
    return lookup.drop_duplicates(subset=['dt'], keep='last')

try:
    from .industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log, neutralize_by_industry_and_mcap, get_industry_categories
except ImportError:
    from industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log, neutralize_by_industry_and_mcap, get_industry_categories

try:
    from .factor_calculate import (
        AlphaExpressionParser,
        load_and_prepare_data,
        long_to_panel,
        compute_future_return,
    )
except ImportError:
    from factor_calculate import (
        AlphaExpressionParser,
        load_and_prepare_data,
        long_to_panel,
        compute_future_return,
    )

try:
    from .factor_predict import load_unbuyable_stocks
except ImportError:
    from factor_predict import load_unbuyable_stocks

try:
    from .apb_alpha import APB_EXPRESSION, compute_apb_alpha, merge_apb_values
except ImportError:
    from apb_alpha import APB_EXPRESSION, compute_apb_alpha, merge_apb_values

try:
    from .amp_alpha import AMP_EXPRESSION, compute_amp_alpha, merge_amp_values
except ImportError:
    from amp_alpha import AMP_EXPRESSION, compute_amp_alpha, merge_amp_values

# 1.4826 使 MAD 与正态分布标准差等价（σ ≈ 1.4826 × MAD）
MAD_SCALE = 1.4826


def _clip_one_group_mad(args):
    """Worker：对单日 group 做 MAD clip。args = (group_df, alpha_cols, k)"""
    g, alpha_cols, k = args
    out = g.copy()
    for c in alpha_cols:
        if c not in g.columns:
            continue
        vals = g[c].astype(float).values
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        if mad <= 0 or not np.isfinite(mad):
            continue
        lower = med - k * MAD_SCALE * mad
        upper = med + k * MAD_SCALE * mad
        out[c] = g[c].clip(lower=lower, upper=upper)
    return out


def _clip_X_by_mad(X: pd.DataFrame, df_with_dt: pd.DataFrame, alpha_cols: list, k: float = 3.0, n_workers: int = 1) -> pd.DataFrame:
    """按日分组，对每列用 median±k×MAD 做 clip 去极值。
    超过 中位数±k×1.4826×MAD 的值裁剪到边界；按日横截面计算，避免使用未来信息。
    n_workers>1 且分组数>4 时启用多进程并行。"""
    if not alpha_cols or 'dt' not in df_with_dt.columns:
        return X
    if not X.index.equals(df_with_dt.index):
        raise ValueError("X 与 df_with_dt 索引不一致，无法按位置对齐")
    X = X.copy()
    work = df_with_dt[['dt']].copy()
    for col in alpha_cols:
        if col not in X.columns:
            continue
        work[col] = X[col].values

    groups = [(g, alpha_cols, k) for _, g in work.groupby('dt')]
    n_groups = len(groups)

    if n_workers > 1 and n_groups > 4:
        n_workers = min(n_workers, n_groups, os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(_clip_one_group_mad, groups))
        clipped = pd.concat(results, axis=0).reindex(work.index)
    else:
        clipped = pd.concat([_clip_one_group_mad(args) for args in groups], axis=0).reindex(work.index)
    for col in alpha_cols:
        if col in clipped.columns:
            X[col] = clipped[col].values
    return X


def _filter_unbuyable(df: pd.DataFrame, unbuyable_map: dict) -> pd.DataFrame:
    """排除信号日 T 涨跌停/停牌的样本（T 日尾盘不可买），引用 load_unbuyable_stocks 结果。
    保留原始 index，以便与 X_full 正确对齐。merge 会重置 index，需保留 orig_idx 以便与 X_full 对齐。
    使用 sorted(codes) 保证可复现性（set 迭代顺序非确定性）。"""
    if not unbuyable_map or 'dt' not in df.columns or '代码' not in df.columns:
        return df
    exclude_rows = []
    for dt in sorted(unbuyable_map.keys()):
        for c in sorted(unbuyable_map[dt]):
            exclude_rows.append({'_ex_dt': pd.Timestamp(dt).normalize(), '_ex_code': str(c)})
    if not exclude_rows:
        return df
    exclude_df = pd.DataFrame(exclude_rows)
    df = df.copy()
    orig_idx = df.index  # merge 会重置 index，需保留以便与 X_full 对齐
    df['_dt_norm'] = pd.to_datetime(df['dt']).dt.normalize()
    df = df.merge(exclude_df, left_on=['_dt_norm', '代码'], right_on=['_ex_dt', '_ex_code'], how='left', indicator=True)
    kept = df['_merge'] == 'left_only'
    df = df.loc[kept].drop(columns=['_merge', '_dt_norm', '_ex_dt', '_ex_code'], errors='ignore')
    df.index = orig_idx[kept]  # 恢复原始 index
    return df


# 中性化多进程 worker 用全局变量
_df_work_neutral = None


def _init_neutralize_worker(df_work, seed=42):
    """中性化 worker 初始化：加载 df_work，固定种子保证可复现"""
    global _df_work_neutral
    _df_work_neutral = df_work
    np.random.seed(seed)
    random.seed(seed)


def _neutralize_one_col(args):
    """对单列做行业 + 市值对数联合中性化，供多进程调用"""
    col, values = args
    _df_work_neutral['_val'] = values
    n = neutralize_by_industry_and_mcap(
        _df_work_neutral, '_val', '行业类型', '总市值(万元)', 'dt'
    )
    return col, n.values


def save_factor_cache(
    base_dir: str,
    X_aligned: pd.DataFrame,
    df: pd.DataFrame,
    coef: np.ndarray,
    intercept: float,
    valid_exprs: list,
    train_before: str = None,
    cache_dir: str = None,
    scale_per_stock_df: pd.DataFrame = None,
    scale_mode: str = None,
    global_scale_columns: dict = None,
    rolling_scale_columns: list | None = None,
    index_residualize_meta: dict = None,
    model_feature_columns: list | None = None,
    sector_post_filter: dict | None = None,
    sector_breadth_columns: list | None = None,
    per_stock_rolling_columns: list | None = None,
):
    """将因子值、标准化参数、线性回归权重保存到 FACTOR_CACHE_DIR。
    scale_per_stock_df: 按股票标准化时传入，列含 代码、alpha_*_mean、alpha_*_std。
    scale_mode: 显式指定时优先使用，如 'daily_cross_section'、'per_stock'。
    global_scale_columns: daily_cross_section 下对部分列使用训练集全样本 mean/std，如 {'alpha_91': {'mean': m, 'std': s}}。
    rolling_scale_columns: 板块宽表、市场 regime 等列，预测时按日 rolling z-score（参数见 linear_weights.json）。
    per_stock_rolling_columns: 按股票自身 rolling z-score 的列（如成交金额），预测时直接用原值，跳过横截面标准化。"""
    if cache_dir is None:
        cache_dir = os.path.join(base_dir, FACTOR_CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)

    coef_flat = np.ravel(np.asarray(coef, dtype=float))
    if model_feature_columns:
        if len(coef_flat) != len(model_feature_columns):
            raise ValueError(
                f"coef 与 model_feature_columns 长度不一致: "
                f"coef={len(coef_flat)}, model={len(model_feature_columns)}"
            )
    elif len(coef_flat) != len(valid_exprs):
        raise ValueError(f"coef 与 valid_exprs 长度不一致: coef={len(coef_flat)}, valid_exprs={len(valid_exprs)}")

    # 使用全部行保存，不因 future_return 为 NaN 而剔除（最后一天次日收益未出，但因子值可计算）
    idx = X_aligned.index.intersection(df.index)
    if 'dt' in df.columns and '代码' in df.columns:
        meta = df.loc[idx, ['dt', '代码']].copy()
    else:
        meta = pd.DataFrame(index=idx)
    factor_df = meta.join(X_aligned.loc[idx], how='left')
    if 'future_return' in df.columns:
        factor_df['future_return'] = df.loc[idx, 'future_return'].values
    if 'future_return_raw' in df.columns:
        factor_df['future_return_raw'] = df.loc[idx, 'future_return_raw'].values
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

    alpha_cols = [c for c in X_aligned.columns if c.startswith('alpha_')]
    means = []
    stds = []
    for c in alpha_cols:
        if global_scale_columns and c in global_scale_columns:
            means.append(float(global_scale_columns[c]['mean']))
            stds.append(float(global_scale_columns[c]['std']))
        else:
            means.append(0.0)
            stds.append(1.0)
    scale_df = pd.DataFrame({'column': alpha_cols, 'mean': means, 'std': stds})
    scale_path = os.path.join(cache_dir, 'scaling_params.csv')
    scale_df.to_csv(scale_path, index=False, encoding='utf-8-sig')
    if scale_mode is not None:
        print(f"  标准化参数已保存: {scale_path}, 模式: {scale_mode}")
    elif scale_per_stock_df is not None:
        per_stock_path = os.path.join(cache_dir, 'scaling_params_per_stock.parquet')
        try:
            scale_per_stock_df.to_parquet(per_stock_path, index=False)
        except Exception:
            scale_per_stock_df.to_csv(per_stock_path.replace('.parquet', '.csv'), index=False, encoding='utf-8-sig')
        print(f"  标准化参数已保存: {scale_path}, 按股票参数: {per_stock_path}")
        scale_mode = 'per_stock'
    else:
        print(f"  标准化参数已保存: {scale_path}")
        scale_mode = 'global'

    linear_params = {
        'intercept': float(intercept),
        'coef': coef_flat.tolist(),
        'scale_mode': scale_mode,
        # 行业+市值联合中性化（一次 OLS 取残差）。预测/缓存更新须用同一方法，
        # 否则因子值与权重不匹配。旧缓存无此字段 → factor_cache_update 会提示重训。
        'neutralize_method': 'industry_mcap_joint',
    }
    if global_scale_columns:
        linear_params['global_scale_columns'] = {
            k: {'mean': float(v['mean']), 'std': float(v['std'])}
            for k, v in global_scale_columns.items()
        }
    if rolling_scale_columns:
        linear_params['rolling_scale_columns'] = list(rolling_scale_columns)
        linear_params['rolling_scale_window'] = ROLLING_SCALE_WINDOW
        linear_params['rolling_scale_min_periods'] = ROLLING_SCALE_MIN_PERIODS
    if per_stock_rolling_columns:
        linear_params['per_stock_rolling_columns'] = list(per_stock_rolling_columns)
    if model_feature_columns:
        linear_params['model_feature_columns'] = list(model_feature_columns)
    if sector_breadth_columns:
        linear_params['sector_breadth_columns'] = list(sector_breadth_columns)
    if sector_post_filter:
        linear_params['sector_post_filter'] = sector_post_filter
    if train_before is not None:
        linear_params['train_before'] = train_before
    if index_residualize_meta:
        linear_params['index_residualize'] = index_residualize_meta
    linear_path = os.path.join(cache_dir, 'linear_weights.json')
    with open(linear_path, 'w', encoding='utf-8') as f:
        json.dump(linear_params, f, ensure_ascii=False, indent=2)
    print(f"  线性回归权重已保存: {linear_path}")

    expr_list = []
    try:
        from build_factor_category_map import ALPHA_CATEGORY, AUX_CATEGORY
    except ImportError:
        try:
            from factor_gen.build_factor_category_map import ALPHA_CATEGORY, AUX_CATEGORY
        except ImportError:
            ALPHA_CATEGORY, AUX_CATEGORY = {}, {}
    for i, expr in valid_exprs:
        cat = ALPHA_CATEGORY.get(expr) or AUX_CATEGORY.get(expr) or "other"
        expr_list.append({
            "alpha_idx": i,
            "expression": expr,
            "primary_family": cat,
            "family": [cat],
        })
    expr_path = os.path.join(cache_dir, 'alpha_expressions.json')
    with open(expr_path, 'w', encoding='utf-8') as f:
        json.dump(expr_list, f, ensure_ascii=False, indent=2)
    print(f"  因子表达式已保存: {expr_path}")

    col_to_coef: dict[str, float] = {}
    if model_feature_columns:
        for c, v in zip(model_feature_columns, coef_flat.tolist()):
            col_to_coef[c] = float(v)
    else:
        for i, _ in valid_exprs:
            col = f'alpha_{i}'
            if len(col_to_coef) < len(coef_flat):
                col_to_coef[col] = float(coef_flat[len(col_to_coef)])
    weights_df = pd.DataFrame({
        'alpha_idx': [i for i, _ in valid_exprs],
        'expression': [expr for _, expr in valid_exprs],
        'coef': [col_to_coef.get(f'alpha_{i}', 0.0) for i, _ in valid_exprs],
        'in_model': [
            (f'alpha_{i}' in model_feature_columns) if model_feature_columns
            else (f'alpha_{i}' in col_to_coef)
            for i, _ in valid_exprs
        ],
    })
    weights_path = os.path.join(cache_dir, 'linear_alpha_weights.csv')
    weights_df.to_csv(weights_path, index=False, encoding='utf-8-sig')
    print(f"  线性因子权重已保存: {weights_path}")


from index_data import index_data_path, index_excel_path, load_index_data
from stock_data import stock_data_path

try:
    from jq_common import universe_factor_paths
except ImportError:
    universe_factor_paths = None


def _resolve_universe(args) -> str:
    import os
    return getattr(args, "universe", None) or os.environ.get("ALPHA_UNIVERSE", "csi800")


def load_stock_name_map(data_csv: str) -> pd.DataFrame:
    """代码 -> 股票名称（行情 CSV 的「简称」列）。"""
    if not data_csv or not os.path.exists(data_csv):
        return pd.DataFrame(columns=['代码', '股票名称'])
    try:
        nd = pd.read_csv(
            data_csv, encoding='utf-8-sig', usecols=['代码', '简称'], low_memory=False
        )
    except (ValueError, KeyError):
        return pd.DataFrame(columns=['代码', '股票名称'])
    nd = nd.drop_duplicates(subset=['代码'], keep='first')
    nd['代码'] = nd['代码'].astype(str)
    return nd.rename(columns={'简称': '股票名称'})


def index_future_return_by_dt(excel_path: str) -> pd.Series:
    """
    与 compute_future_return 对齐：行 dt=t 上的值为 t 收盘 -> t+1 收盘 的指数收益。
    Excel「涨跌幅」为当日指数收益时，次日持有期收益取下一交易日的涨跌幅。
    """
    idx = load_index_data(excel_path)
    s = pd.to_numeric(idx['指数涨跌幅'], errors='coerce').sort_index()
    fwd = s.shift(-1)
    fwd.index = pd.to_datetime(fwd.index).normalize()
    return fwd.rename('index_future_return')


def residualize_future_return_against_index(
    df: pd.DataFrame,
    base_dir: str,
    train_mask: pd.Series,
    *,
    min_obs_per_stock: int = 2,
    excel_path: str | None = None,
    cache_dir: str | None = None,
    data_csv: str | None = None,
    residualize_label: bool = True,
    universe: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    每只股票在训练集上单独估计 r_i,t = b0_i + b1_i * r_index,t + eps_i,t。

    residualize_label=True（默认）：全时段 future_return 改为 eps，并保留 future_return_raw。
    residualize_label=False：仅估计并保存 b0/b1，future_return 仍为原始次日收益。

    训练样本数 < min_obs_per_stock 的股票：b0_i=b1_i=0。

    universe: 决定默认指数路径（默认读 ALPHA_UNIVERSE）。
    """
    path = excel_path or index_excel_path(base_dir, universe=universe)
    if not os.path.exists(path):
        raise FileNotFoundError(f"指数 Excel 不存在，无法做收益残差化: {path}")

    min_obs = max(2, int(min_obs_per_stock))

    idx_fwd = index_future_return_by_dt(path)
    out = df.copy()
    if residualize_label:
        out['future_return_raw'] = out['future_return']
    dt_norm = pd.to_datetime(out['dt']).dt.normalize()
    out['_index_ret'] = dt_norm.map(idx_fwd)

    if train_mask is None:
        train_mask = pd.Series(True, index=out.index)
    else:
        train_mask = train_mask.reindex(out.index, fill_value=False)

    resid = pd.Series(np.nan, index=out.index, dtype=float)
    beta_rows: list[dict] = []
    n_fitted = 0
    n_zero_beta = 0

    for code, g in out.groupby('代码', sort=False):
        code_s = str(code)
        gfit = g.loc[train_mask.reindex(g.index, fill_value=False)].dropna(
            subset=['future_return', '_index_ret']
        )
        n_train = len(gfit)
        if n_train >= min_obs:
            X = np.column_stack([np.ones(n_train), gfit['_index_ret'].astype(float).values])
            c, *_ = np.linalg.lstsq(
                X, gfit['future_return'].astype(float).values, rcond=None
            )
            b0, b1 = float(c[0]), float(c[1])
            n_fitted += 1
        else:
            b0, b1 = 0.0, 0.0
            n_zero_beta += 1

        beta_rows.append({
            '代码': code_s,
            'b0': b0,
            'b1': b1,
            'n_train_obs': n_train,
        })
        y = g['future_return'].astype(float).values
        pred = b0 + b1 * g['_index_ret'].astype(float).values
        resid.loc[g.index] = y - pred

    if residualize_label:
        out['future_return'] = resid.values
    out.drop(columns=['_index_ret'], inplace=True)

    betas_df = pd.DataFrame(beta_rows)
    name_csv = data_csv or stock_data_path(base_dir)
    names = load_stock_name_map(name_csv)
    if not names.empty:
        betas_df = betas_df.merge(names, on='代码', how='left')
        betas_df['股票名称'] = betas_df['股票名称'].fillna('')
    else:
        betas_df['股票名称'] = ''
    betas_df = betas_df[['代码', '股票名称', 'b0', 'b1', 'n_train_obs']]

    betas_file = 'index_residualize_betas.csv'
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        betas_path = os.path.join(cache_dir, betas_file)
        betas_df.to_csv(betas_path, index=False, encoding='utf-8-sig')

    b1 = betas_df['b1'].astype(float)
    meta = {
        'mode': 'per_stock_vector',
        'index_excel': path,
        'min_obs_per_stock': min_obs,
        'n_stocks': int(len(betas_df)),
        'n_stocks_fitted': int(n_fitted),
        'n_stocks_zero_beta_fallback': int(n_zero_beta),
        'betas_file': betas_file,
        'beta1_mean': float(b1.mean()),
        'beta1_median': float(b1.median()),
        'residualize_label': bool(residualize_label),
        'note': (
            '每只股票一对 (b0,b1)；残差=future_return_raw-(b0+b1*指数次日收益)'
            if residualize_label
            else '每只股票一对 (b0,b1)；训练标签为原始次日收益，未替换 future_return'
        ),
    }
    return out, meta


def add_index_beta_factors(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    betas_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list]:
    """
    将训练期估计的每股 b1 作为回归特征加入 X（不随交易日变化，按代码映射）。
    与残差标签配合：模型可在剥离 beta 后的 y 上显式利用个股对指数的敏感度。
    """
    if betas_df is None or betas_df.empty:
        return X, valid_exprs
    if '代码' not in betas_df.columns or 'b1' not in betas_df.columns:
        return X, valid_exprs

    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1
    betas = betas_df.copy()
    betas['代码'] = betas['代码'].astype(str)
    bmap = betas.set_index('代码')
    codes = df['代码'].astype(str)

    X = X.copy()
    col = f'alpha_{next_idx}'
    X[col] = codes.map(bmap['b1']).fillna(0.0).astype(float).values
    valid_exprs = valid_exprs + [(next_idx, INDEX_BETA_EXPR_NAMES[0])]
    return X, valid_exprs


def add_extra_factors(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    base_dir: str,
    *,
    industry_categories: list | None = None,
    include_sector_breadth: bool = False,
) -> tuple:
    """
    将成交量、换手率、市盈率、市值、净利润、营业收入、净资产、个股动量加入 X。
    涨跌幅(%) 仅用于计算个股动量/板块宽表，不作为模型特征。
    成交量(万股)、总市值(万元)、营业收入、净资产 在加入前做 log1p 对数处理。
    注：成交金额(万元) 已移除（与总市值高度共线，横截面标准化主要反映市值效应）。
    行业类型 one-hot 不写入（训练/预测均不使用；行业仍用于中性化、动量、后筛选）。
    include_sector_breadth=False 时不写入 64 列板块宽表（涨跌幅+上涨占比），仅供预测后筛选时在 sector_post_filter 计算。
    返回 (X_extended, valid_exprs_extended)
    """
    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1

    # ① 获取行业映射（用于板块宽表/后筛选；不写 one-hot、不算行业动量）
    industry_series = get_industry_for_df(df[['dt', '代码']].copy(), base_dir, verbose=True)
    ind_cats = industry_categories if industry_categories is not None else get_industry_categories(base_dir)

    # ② 提取各基本面字段（log1p 处理大数值：成交量、市值、营业收入、净资产）
    if '涨跌幅(%)' in df.columns:
        pct_raw = df['涨跌幅(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', '')
        extra_pct = pd.to_numeric(pct_raw, errors='coerce').fillna(0).values / 100
    else:
        extra_pct = np.zeros(len(df))
    if '成交量(万股)' in df.columns:
        raw = pd.to_numeric(df['成交量(万股)'], errors='coerce').fillna(0).values
        extra_vol = np.log1p(np.maximum(raw, 0))
    else:
        extra_vol = np.zeros(len(df))
    # 注：成交金额(万元) 已移除（与总市值高度共线，横截面标准化主要反映市值效应；
    #     成交量(万股) + 换手率(%) 已能覆盖流动性信号）
    if '换手率(%)' in df.columns:
        turn_raw = df['换手率(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', '')
        extra_turn = pd.to_numeric(turn_raw, errors='coerce').fillna(0).values / 100
    else:
        extra_turn = np.zeros(len(df))
    if 'PE市盈率' in df.columns:
        extra_pe = pd.to_numeric(df['PE市盈率'], errors='coerce').fillna(0).values
    else:
        extra_pe = np.zeros(len(df))
    if '总市值(万元)' in df.columns:
        raw = pd.to_numeric(df['总市值(万元)'], errors='coerce').fillna(0).values
        extra_mcap = np.log1p(np.maximum(raw, 0))
    else:
        extra_mcap = np.zeros(len(df))
    if '净利润' in df.columns:
        extra_net_profit = pd.to_numeric(df['净利润'], errors='coerce').fillna(0).values
    else:
        extra_net_profit = np.zeros(len(df))
    if '营业收入' in df.columns:
        raw = pd.to_numeric(df['营业收入'], errors='coerce').fillna(0).values
        extra_revenue = np.log1p(np.maximum(raw, 0))
    else:
        extra_revenue = np.zeros(len(df))
    if '净资产' in df.columns:
        raw = pd.to_numeric(df['净资产'], errors='coerce').fillna(0).values
        extra_net_assets = np.log1p(np.maximum(raw, 0))
    else:
        extra_net_assets = np.zeros(len(df))

    # ②b 时变特征：个股动量（行业动量已移除；板块宽表仅 include_sector_breadth 时生成）
    tmp = df[['dt', '代码']].copy()
    tmp['ret'] = extra_pct
    tmp['个股动量_5d'] = tmp.groupby('代码')['ret'].transform(lambda s: s.rolling(5, min_periods=1).sum())
    tmp['个股动量_20d'] = tmp.groupby('代码')['ret'].transform(lambda s: s.rolling(20, min_periods=1).sum())
    tmp['行业'] = np.asarray(industry_series)

    sector_wide_cols: list[str] = []
    sector_wide_arrays: list[tuple] = []
    if include_sector_breadth:
        # ②c 板块截面：每日各行业涨跌幅、上涨家数占比（按 dt 宽表合并，同日全市场相同）
        tmp['_up'] = (tmp['ret'] > 0).astype(np.float64)
        sector_daily = tmp.groupby(['dt', '行业'], as_index=False).agg(
            板块涨跌幅=('ret', 'mean'),
            板块上涨家数=('_up', 'sum'),
            板块总家数=('ret', 'count'),
        )
        sector_daily['板块上涨家数占比'] = (
            sector_daily['板块上涨家数'] / sector_daily['板块总家数'].replace(0, np.nan)
        ).fillna(0.0)
        sector_wide_parts = []
        for metric in ('板块涨跌幅', '板块上涨家数占比'):
            piv = sector_daily.pivot(index='dt', columns='行业', values=metric)
            piv = piv.reindex(columns=ind_cats, fill_value=0.0)
            piv.columns = [f'{metric}_{cat}' for cat in ind_cats]
            sector_wide_parts.append(piv)
        sector_wide = pd.concat(sector_wide_parts, axis=1).reset_index()
        tmp = tmp.merge(sector_wide, on='dt', how='left')
        sector_wide_cols = [c for part in sector_wide_parts for c in part.columns]
        tmp[sector_wide_cols] = tmp[sector_wide_cols].fillna(0.0)
        sector_wide_arrays = [
            (tmp[col].fillna(0.0).values, col) for col in sector_wide_cols
        ]

    extra_stock_mom_5 = tmp['个股动量_5d'].fillna(0.0).values
    extra_stock_mom_20 = tmp['个股动量_20d'].fillna(0.0).values

    # ③ 合并为 alpha_* 列写入 X
    X = X.copy()
    cur = next_idx
    for i, (arr, name) in enumerate([
        (extra_vol, '成交量(万股)'),
        (extra_turn, '换手率(%)'),
        (extra_pe, 'PE市盈率'),
        (extra_mcap, '总市值(万元)'),
        (extra_net_profit, '净利润'),
        (extra_revenue, '营业收入'),
        (extra_net_assets, '净资产'),
        (extra_stock_mom_5, '个股动量_5d'),
        (extra_stock_mom_20, '个股动量_20d'),
    ] + sector_wide_arrays):
        col = f'alpha_{cur + i}'
        X[col] = np.asarray(arr, dtype=float)
        valid_exprs = valid_exprs + [(cur + i, name)]

    return X, valid_exprs


SECTOR_BREADTH_WIDE_METRICS = ('板块涨跌幅', '板块上涨家数占比')


def log_sector_breadth_exprs(valid_exprs: list) -> None:
    """打印板块宽表特征列数（涨跌幅 + 上涨家数占比 × 行业数）。"""
    sector_exprs = [e for _, e in valid_exprs if e.startswith('板块')]
    if not sector_exprs:
        return
    n_ind = sum(1 for e in sector_exprs if e.startswith('板块涨跌幅_'))
    print(f"  板块宽表特征: 共 {len(sector_exprs)} 列（涨跌幅 {n_ind} + 上涨家数占比 {len(sector_exprs) - n_ind}）")


def add_index_market_factors(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    base_dir: str,
    *,
    excel_path: str | None = None,
) -> tuple[pd.DataFrame, list]:
    """按交易日映射中证800 成交量 log1p（全市场同日同值）。MARKET_INDEX_EXPR_NAMES 为空时跳过。"""
    if not MARKET_INDEX_EXPR_NAMES:
        return X, valid_exprs
    path = excel_path or index_excel_path(base_dir)
    if not os.path.exists(path):
        print(f"  警告: 指数 Excel 不存在 {path}，跳过 {list(MARKET_INDEX_EXPR_NAMES)}")
        return X, valid_exprs

    idx = load_index_data(path)
    dt_norm = pd.to_datetime(df['dt']).dt.normalize()
    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1
    vol = np.log1p(
        np.maximum(pd.to_numeric(idx['指数成交量(股)'], errors='coerce').fillna(0), 0)
    )
    X = X.copy()
    col = f'alpha_{next_idx}'
    X[col] = pd.to_numeric(dt_norm.map(vol), errors='coerce').fillna(0.0).values.astype(float)
    valid_exprs = valid_exprs + [(next_idx, MARKET_INDEX_EXPR_NAMES[0])]
    return X, valid_exprs


def add_apb_research_factor(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    df_work: pd.DataFrame,
) -> tuple[pd.DataFrame, list]:
    """Append APB after the current feature chain without renumbering old columns."""
    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1
    if any(expr == APB_EXPRESSION for _, expr in valid_exprs):
        return X, valid_exprs

    apb_rows = compute_apb_alpha(df)
    values = merge_apb_values(df, apb_rows)
    if values.isna().all():
        raise ValueError("APB 全部为 NaN，请检查行情价格和成交量字段")

    X = X.copy()
    col = f"alpha_{next_idx}"
    X[col] = values.values
    # APB was validated without MAD. It is still neutralized by industry and log mcap,
    # exactly like the research experiment.
    work = df_work.loc[df.index].copy()
    work["_apb"] = values.values
    neutralized = neutralize_by_industry_and_mcap(
        work, "_apb", "行业类型", "总市值(万元)", "dt"
    )
    X[col] = neutralized.values
    return X, valid_exprs + [(next_idx, APB_EXPRESSION)]


def add_amp_research_factor(
    df: pd.DataFrame,
    X: pd.DataFrame,
    valid_exprs: list,
    df_work: pd.DataFrame,
) -> tuple[pd.DataFrame, list]:
    """Append AMP after APB without renumbering old columns."""
    if not any(expr == APB_EXPRESSION for _, expr in valid_exprs):
        raise ValueError("AMP 必须与 APB 同时启用（请先追加 --apb）")
    next_idx = max([i for i, _ in valid_exprs], default=-1) + 1
    if any(expr == AMP_EXPRESSION for _, expr in valid_exprs):
        return X, valid_exprs

    amp_rows = compute_amp_alpha(df)
    values = merge_amp_values(df, amp_rows)
    if values.isna().all():
        raise ValueError("AMP 全部为 NaN，请检查行情价格、涨跌幅、成交量和换手率字段")

    X = X.copy()
    col = f"alpha_{next_idx}"
    X[col] = values.values
    # Match the validated research experiment: neutralize, but do not MAD-clip.
    work = df_work.loc[df.index].copy()
    work["_amp"] = values.values
    neutralized = neutralize_by_industry_and_mcap(
        work, "_amp", "行业类型", "总市值(万元)", "dt"
    )
    X[col] = neutralized.values
    return X, valid_exprs + [(next_idx, AMP_EXPRESSION)]


def load_expr_list_from_cache(cache_dir: str) -> list:
    """从 factor_cache/alpha_expressions.json 读取"""
    path = os.path.join(cache_dir, 'alpha_expressions.json')
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# 从 alphas/Alphas191/2026 直接加载的因子列表（不再从 target_ic.txt 计算）
# ALPHA_LOAD_FROM_CSV = [
#     'alpha192', 'alpha114', 'alpha120', 'alpha140', 'alpha046', 'alpha163', 'alpha195',
#     'alpha041', 'alpha017', 'alpha184', 'alpha196', 'alpha048', 'alpha168', 'alpha012',
#     'alpha121', 'alpha200', 'alpha009', 'alpha204', 'alpha205', 'alpha124',
# ]

ALPHA_LOAD_FROM_CSV = [
    
    # 皮尔逊相关系数小于0.7
    # 'alpha192', 'alpha114', 'alpha120', 'alpha140', 'alpha046', 'alpha163', 'alpha195', 'alpha041', 'alpha017', 'alpha184', 'alpha196', 'alpha048', 'alpha168', 'alpha012', 'alpha121', 'alpha004', 'alpha042', 'alpha008', 'alpha099', 'alpha025', 'alpha038', 'alpha037', 'alpha061', 'alpha001', 'alpha086', 'alpha142', 'alpha185', 'alpha156', 'alpha054', 'alpha166', 'alpha006', 'alpha062', 'alpha035', 'alpha016', 'alpha108', 'alpha032', 'alpha039', 'alpha005', 'alpha002', 'alpha072', 'alpha154', 'alpha170', 'alpha007', 'alpha064', 'alpha091', 'alpha087', 'alpha113', 'alpha056', 'alpha136', 'alpha015', 'alpha157', 'alpha144', 'alpha182', 'alpha105', 'alpha130', 'alpha141', 'alpha073', 'alpha148', 'alpha104', 'alpha092', 'alpha123', 'alpha077', 'alpha115', 'alpha076', 'alpha186', 'alpha181', 'alpha127', 'alpha119', 'alpha013', 'alpha107', 'alpha101', 'alpha169', 'alpha152', 'alpha179', 'alpha044', 'alpha058', 'alpha151', 'alpha074', 'alpha075', 'alpha131', 'alpha135', 'alpha177', 'alpha122', 'alpha036', 'alpha069', 'alpha116', 'alpha176', 'alpha010', 'alpha174', 'alpha162', 'alpha045', 'alpha021', 'alpha022', 'alpha109', 'alpha068', 'alpha200', 'alpha204', 'alpha205', 'alpha124'
    
    # 中性化后，皮尔逊相关系数小于0.7
    # 'alpha192', 'alpha114', 'alpha140', 'alpha046', 'alpha163', 'alpha171', 'alpha184', 'alpha041', 'alpha048', 'alpha026', 'alpha121', 'alpha168', 'alpha196', 'alpha111', 'alpha012', 'alpha008', 'alpha099', 'alpha025', 'alpha042', 'alpha166', 'alpha142', 'alpha120', 'alpha037', 'alpha001', 'alpha054', 'alpha061', 'alpha185', 'alpha098', 'alpha002', 'alpha156', 'alpha004', 'alpha062', 'alpha006', 'alpha183', 'alpha035', 'alpha072', 'alpha038', 'alpha108', 'alpha086', 'alpha039', 'alpha033', 'alpha007', 'alpha170', 'alpha165', 'alpha005', 'alpha032', 'alpha164', 'alpha016', 'alpha091', 'alpha015', 'alpha064', 'alpha144', 'alpha087', 'alpha136', 'alpha113', 'alpha182', 'alpha154', 'alpha103', 'alpha125', 'alpha157', 'alpha105', 'alpha056', 'alpha073', 'alpha104', 'alpha130', 'alpha191', 'alpha123', 'alpha092', 'alpha181', 'alpha148', 'alpha141', 'alpha085', 'alpha077', 'alpha127', 'alpha115', 'alpha013', 'alpha076', 'alpha129', 'alpha186', 'alpha119', 'alpha101', 'alpha107', 'alpha180', 'alpha068', 'alpha169', 'alpha028', 'alpha151', 'alpha152', 'alpha179', 'alpha060', 'alpha146', 'alpha044', 'alpha074', 'alpha084', 'alpha155', 'alpha058', 'alpha094', 'alpha131', 'alpha075', 'alpha132', 'alpha036', 'alpha177', 'alpha134', 'alpha116', 'alpha122',  'alpha145', 'alpha176', 'alpha188', 'alpha069', 'alpha011', 'alpha021', 'alpha162', 'alpha043', 'alpha045', 'alpha200', 'alpha178', 'alpha109',  'alpha117', 'alpha159', 'alpha158', 'alpha205'
    
    # 中性化后，筛选 |ic|>0.01 |icir|>0.2 , 皮尔逊相关系数小于0.7 
    'alpha192', 'alpha114', 'alpha046', 'alpha120', 'alpha140', 'alpha163', 'alpha026', 'alpha171', 'alpha184', 'alpha111', 'alpha041', 'alpha048', 'alpha196', 'alpha121', 'alpha168', 'alpha008', 'alpha012', 'alpha098', 'alpha166', 'alpha025', 'alpha099', 'alpha042', 'alpha037', 'alpha054', 'alpha142', 'alpha183', 'alpha001', 'alpha061', 'alpha185', 'alpha038', 'alpha164', 'alpha002', 'alpha004', 'alpha156', 'alpha165', 'alpha086', 'alpha006', 'alpha062', 'alpha170', 'alpha033', 'alpha035', 'alpha108', 'alpha072', 'alpha016', 'alpha039', 'alpha005', 'alpha032', 'alpha007', 'alpha091', 'alpha064', 'alpha087', 'alpha136', 'alpha182', 'alpha113', 'alpha179', 'alpha028', 'alpha152', 'alpha169', 'alpha044', 'alpha151', 'alpha074', 'alpha075', 'alpha058', 'alpha084', 'alpha146', 'alpha060', 'alpha036', 'alpha131', 'alpha155', 'alpha094', 'alpha122', 'alpha177', 'alpha145', 'alpha176', 'alpha116', 'alpha188', 'alpha069', 'alpha132', 'alpha021', 'alpha045', 'alpha134', 'alpha162', 'alpha043', 'alpha011', 'alpha109', 'alpha200', 'alpha178', 'alpha117', 'alpha158', 'alpha159', 'alpha205'
]


def load_alpha_values_from_csv(
    alpha_dirs: str | list[str],
    alpha_names: list,
    df: pd.DataFrame,
) -> tuple:
    """
    从一个或多个因子目录加载宽表 CSV，与 df 对齐。

    alpha_dirs 支持两种形式：
      - 单个目录字符串：'alphas/Alphas191/2026'
      - 逗号分隔字符串或多元素列表（日内因子 in_* 会被忽略）

    Returns:
        (X, valid_exprs): X 与 df 同索引，列 alpha_0, alpha_1, ...；
        valid_exprs = [(0, 'alpha192'), ...]，每个元组额外带 (idx, name, dir) 信息可选。
    """
    # 归一化为目录列表
    if isinstance(alpha_dirs, str):
        dirs = [d.strip() for d in alpha_dirs.split(',') if d.strip()]
    else:
        dirs = [str(d).strip() for d in alpha_dirs if str(d).strip()]
    if not dirs:
        raise ValueError("alpha_dirs 为空")

    X = pd.DataFrame(index=df.index)
    valid_exprs = []
    missing: list[str] = []

    for i, alpha_name in enumerate(alpha_names):
        if is_intraday_expr(alpha_name):
            continue
        # 在多个目录里按顺序找第一个存在的 CSV
        path = None
        for d in dirs:
            cand = os.path.join(d, f"{alpha_name}.csv")
            if os.path.exists(cand):
                path = cand
                break
        if path is None:
            missing.append(alpha_name)
            continue
        try:
            df_alpha = pd.read_csv(path, index_col=0)
            df_alpha.index = pd.to_datetime(df_alpha.index)
            long_df = df_alpha.stack().reset_index()
            long_df.columns = ['dt', '代码', 'alpha']
            long_df['dt'] = pd.to_datetime(long_df['dt'])
            merged = df[['dt', '代码']].merge(
                long_df[['dt', '代码', 'alpha']], on=['dt', '代码'], how='left'
            )
            X[f'alpha_{i}'] = merged['alpha'].values
            valid_exprs.append((i, alpha_name))
        except Exception as e:
            print(f"  警告: 加载 {alpha_name} 失败（{path}）: {e}")

    if missing:
        print(f"  警告: {len(missing)} 个因子在所有目录都未找到，已跳过: {missing}")
    return X, valid_exprs


def main():
    parser = argparse.ArgumentParser(
        description='因子训练（原始）：计算 alpha 因子值，线性回归，保存到 factor_cache'
    )
    parser.add_argument('--data-csv', type=str, default=None,
                        help='行情 CSV 路径')
    parser.add_argument('--alpha-dir', type=str, default=None,
                        help='因子 CSV 目录，可逗号分隔多个，按顺序查找。默认 alphas/Alphas191/2026（不含日内因子）')
    parser.add_argument('--alpha-list', type=str, default=None,
                        help='指定加载的 alpha 因子，逗号分隔，如 alpha192,alpha114,alpha046；默认使用 ALPHA_LOAD_FROM_CSV')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'缓存目录，默认 <项目根>/{FACTOR_CACHE_DIR}')
    parser.add_argument('--train-before', type=str, default=None,
                        help='训练截止日期，如 2026-01-01，仅使用该日期之前的数据')
    parser.add_argument('--train-years', type=str, default=None,
                        help='指定训练年份，逗号分隔，如 2020,2021,2022,2023,2024；与 train-before 同时使用时取交集')
    parser.add_argument('--workers', type=int, default=16,
                        help='计算 alpha 因子时的进程数，默认 4；设为 1 则串行')
    parser.add_argument('--no-mad', action='store_true',
                        help='禁用 MAD 异常值截断（alpha 因子；净利润/营业收入/净资产已不再做 MAD）')
    parser.add_argument('--mad-k', type=float, default=3.0,
                        help='MAD 截断系数 k：超过 中位数±k×1.4826×MAD 的值裁剪到边界，默认 3.0')
    parser.add_argument(
        '--sector-filter-window',
        type=int,
        default=5,
        help='预测后筛选：板块近 N 日累计涨跌幅排名（交易日数，任意正整数），默认 5',
    )
    parser.add_argument(
        '--sector-filter-top-n',
        type=int,
        default=10,
        help='预测后保留动量最高的 N 个板块成分股，默认 10',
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
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，保证可复现性，默认 42')
    parser.add_argument(
        '--index-residual',
        action='store_true',
        help='训练标签改为指数残差次日收益（默认：原始次日收益，仅估计 beta 并加入 b1 特征）',
    )
    parser.add_argument(
        '--no-index-beta-feature',
        action='store_true',
        help='不估计指数 beta、不加入 指数残差b1 特征（与 --index-residual 互斥时优先跳过 beta）',
    )
    parser.add_argument(
        '--apb',
        action='store_true',
        help='追加 APB_5d_mean20 到当前特征链末尾（影子训练用，不重排旧特征）',
    )
    parser.add_argument(
        '--amp',
        action='store_true',
        help='追加 AMP_IDEAL_20_LAM6 到 APB 之后的特征链末尾（需同时启用 --apb）',
    )
    parser.add_argument('--index-excel', type=str, default=None, help='指数日频数据（默认 jq csi800_jq_index_daily.csv）')
    parser.add_argument(
        '--index-residual-min-obs',
        type=int,
        default=2,
        help='按股估计 beta 的最少训练样本数（默认 2），不足则 b0=b1=0',
    )
    parser.add_argument('--universe', default=None,
                        help='universe: csi800|csi300|csi500（默认 csi800，读 ALPHA_UNIVERSE）。'
                             '决定默认 cache_dir/alpha_dir/data_csv/index_excel 路径。')
    args = parser.parse_args()

    # 固定随机种子，保证每次运行结果一致
    np.random.seed(args.seed)
    random.seed(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    universe = _resolve_universe(args)
    # 显式同步到环境变量，确保下游 industry_neutralize._active_universe() 等读取到
    # 与 --universe 一致的值（否则会回退到默认 csi800，加载错误的行业 panel）。
    os.environ["ALPHA_UNIVERSE"] = universe
    fp = universe_factor_paths(universe) if universe_factor_paths else None
    if args.cache_dir:
        cache_dir = args.cache_dir
    elif fp:
        cache_dir = fp["cache_dir"]
    else:
        cache_dir = os.path.join(base_dir, FACTOR_CACHE_DIR)
    data_csv = args.data_csv or stock_data_path(base_dir, universe=universe)
    if args.alpha_dir:
        alpha_dir = args.alpha_dir
    elif fp:
        alpha_dir = fp["alpha_dir"]
    else:
        alpha_dir = default_alpha_dir(base_dir, universe)
    # 统一成列表用于日志展示
    _alpha_dirs = [d.strip() for d in alpha_dir.split(',') if d.strip()] if isinstance(alpha_dir, str) else [alpha_dir]

    print("=" * 60)
    print(f"因子训练（原始）  universe={universe}")
    print("=" * 60)
    print(f"  随机种子: {args.seed}（保证可复现）")
    print(f"  训练标签: {'指数残差次日收益' if args.index_residual else '原始次日收益'}")
    print(f"  指数残差b1 特征: {'否' if args.no_index_beta_feature else '是'}")
    print(f"  cache_dir: {cache_dir}")
    print(f"  alpha_dir: {alpha_dir}")
    print(f"  data_csv: {data_csv}")

    # 1. 加载数据（全部日期）
    print("\n[1/5] 加载数据...")
    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt'])
    df_full['future_return'] = compute_future_return(df_full)
    print(f"  全量数据: {len(df_full)} 行")

    index_residualize_meta = None
    need_index_betas = args.index_residual or not args.no_index_beta_feature
    if need_index_betas:
        train_mask = pd.Series(True, index=df_full.index)
        if args.train_before:
            train_mask &= df_full['dt'] < pd.Timestamp(args.train_before)
        if args.train_years:
            years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
            if years:
                train_mask &= pd.to_datetime(df_full['dt']).dt.year.isin(years)
        label_desc = '指数残差' if args.index_residual else '原始'
        print(f"\n[1b/5] 估计每股指数 beta（训练标签: {label_desc}次日收益）...")
        df_full, index_residualize_meta = residualize_future_return_against_index(
            df_full,
            base_dir,
            train_mask,
            min_obs_per_stock=args.index_residual_min_obs,
            excel_path=args.index_excel,
            cache_dir=cache_dir,
            data_csv=data_csv,
            residualize_label=args.index_residual,
            universe=universe,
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

    # 2. 从 alphas/Alphas191/2026 直接加载指定的 alpha 因子
    alpha_names = filter_intraday_alpha_names(
        [x.strip() for x in args.alpha_list.split(',') if x.strip()]
        if getattr(args, 'alpha_list', None) else list(ALPHA_LOAD_FROM_CSV)
    )
    print(f"\n[2/5] 从 {len(_alpha_dirs)} 个目录加载 {len(alpha_names)} 个因子: {_alpha_dirs}")
    for d in _alpha_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"因子目录不存在: {d}")
    X_full, valid_exprs = load_alpha_values_from_csv(_alpha_dirs, alpha_names, df_full)
    if not valid_exprs:
        raise ValueError("无有效因子加载成功")
    print(f"  成功加载 {len(valid_exprs)} 个因子: {[e[1] for e in valid_exprs]}")
    cols = [f'alpha_{i}' for i, _ in valid_exprs]
    X_full = X_full[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_full = X_full.clip(-1e10, 1e10)  # 防止 alpha017 等因子产生极端值导致 mean/std 溢出
    # 提前确定训练集索引（用于 MAD 截断、标准化等）
    if args.train_before:
        df_train = df_full[df_full['dt'] < pd.Timestamp(args.train_before)]
        train_desc = f"dt < {args.train_before}"
    else:
        df_train = df_full.copy()
        train_desc = "全部数据"
    if args.train_years:
        years = [int(y.strip()) for y in args.train_years.split(',') if y.strip()]
        if years:
            df_train['_year'] = pd.to_datetime(df_train['dt']).dt.year
            df_train = df_train[df_train['_year'].isin(years)].drop(columns=['_year'])
            train_desc = f"年份 {years}" + (f"，且 {train_desc}" if args.train_before else "")
    dates_train = sorted(df_train['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_train)
    if unbuyable_map:
        n_before = len(df_train)
        df_train = _filter_unbuyable(df_train, unbuyable_map)
        n_excl = n_before - len(df_train)
    # MAD 异常值截断（中位数±k×1.4826×MAD，按日横截面）
    if not args.no_mad:
        X_full = _clip_X_by_mad(X_full, df_full, cols, k=args.mad_k, n_workers=getattr(args, 'workers', 1))
        print(f"  MAD 异常值截断 (k={args.mad_k}): 已对 {len(cols)} 个因子裁剪（按日横截面）")
    else:
        print(f"  MAD 异常值截断: 已禁用 (--no-mad)")
    # 行业中性化 + 市值对数中性化（回归残差法）
    n_neutral_workers = min(args.workers or 4, len(cols), os.cpu_count() or 4)
    print(f"  行业中性化、市值对数中性化（alpha 因子）{'（' + str(n_neutral_workers) + ' 进程并行）' if n_neutral_workers > 1 else ''}...")
    df_work = df_full[['dt', '代码']].copy()
    df_work['行业类型'] = get_industry_for_df(df_work, base_dir)
    if '总市值(万元)' in df_full.columns:
        df_work['总市值(万元)'] = pd.to_numeric(df_full['总市值(万元)'], errors='coerce').fillna(0).values
    else:
        df_work['总市值(万元)'] = 0.0
    if n_neutral_workers <= 1:
        for col in cols:
            df_work['_val'] = X_full[col].values
            neutralized = neutralize_by_industry_and_mcap(
                df_work, '_val', '行业类型', '总市值(万元)', 'dt'
            )
            X_full[col] = neutralized.values
    else:
        tasks = [(col, X_full[col].values.copy()) for col in cols]
        with Pool(processes=n_neutral_workers, initializer=_init_neutralize_worker, initargs=(df_work, args.seed)) as pool:
            results = pool.map(_neutralize_one_col, tasks)
        for col, values in results:
            X_full[col] = values
    print("  加入额外因子：成交量、市值、基本面、个股动量（不含涨跌幅、行业动量、行业 one-hot、板块宽表）...")
    ind_cats = get_industry_categories(base_dir)
    X_full, valid_exprs = add_extra_factors(
        df_full, X_full, valid_exprs, base_dir, industry_categories=ind_cats,
        include_sector_breadth=False,
    )
    _idx_excel_for_market = args.index_excel or index_data_path(base_dir, universe=universe)
    X_full, valid_exprs = add_index_market_factors(
        df_full, X_full, valid_exprs, base_dir, excel_path=_idx_excel_for_market
    )
    if MARKET_INDEX_EXPR_NAMES:
        print(f"  已加入指数成交量因子（训练集全样本标准化）")
    if index_residualize_meta:
        betas_file = index_residualize_meta.get('betas_file', 'index_residualize_betas.csv')
        betas_path = os.path.join(cache_dir, betas_file)
        if os.path.exists(betas_path):
            betas_df = pd.read_csv(betas_path, encoding='utf-8-sig')
            X_full, valid_exprs = add_index_beta_factors(df_full, X_full, valid_exprs, betas_df)
            print(f"  已加入指数回归系数因子: {list(INDEX_BETA_EXPR_NAMES)}（训练集全样本标准化）")
    if args.apb:
        X_full, valid_exprs = add_apb_research_factor(
            df_full, X_full, valid_exprs, df_work
        )
        apb_idx = next(i for i, expr in valid_exprs if expr == APB_EXPRESSION)
        print(f"  已加入 {APB_EXPRESSION}: alpha_{apb_idx}（行业+市值中性化，不做 MAD）")
    if args.amp:
        X_full, valid_exprs = add_amp_research_factor(
            df_full, X_full, valid_exprs, df_work
        )
        amp_idx = next(i for i, expr in valid_exprs if expr == AMP_EXPRESSION)
        print(f"  已加入 {AMP_EXPRESSION}: alpha_{amp_idx}（行业+市值中性化，不做 MAD）")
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
        print(f"  模型特征: {len(model_cols)} 列（不含行业 one-hot、板块宽表；无板块后筛选）")

    # 净利润、营业收入、净资产不做 MAD 截断：分布高度偏斜（大量 0/缺失、少数大值），
    # MAD 会把大量不同股票裁剪到同一边界，导致信息丢失、预测时出现大量相同值。
    # 4. 线性回归：① 按 train_before、train_years 截取训练集 → ② 剔除 unbuyable → ③ 标准化 → ④ lstsq 求系数
    print(f"\n[4/5] 线性回归（训练数据: {train_desc}，共 {len(df_train)} 行）...")
    if unbuyable_map:
        print(f"  剔除涨停/停牌: {len(unbuyable_map)} 天共 {n_excl} 条，剩余 {len(df_train)} 行")
    common_idx = X_full.index.intersection(df_train.index)
    y_train = df_train.loc[common_idx, 'future_return']
    common_idx = common_idx.intersection(y_train.dropna().index)
    X_train = X_full.loc[common_idx, model_cols]
    y_aligned = y_train.loc[common_idx]
    if len(common_idx) < 10:
        raise ValueError("有效样本不足")

    # ③ 标准化（仅 model_cols）：市场指数列全样本 z-score；市场 regime/板块宽表 rolling20；
    #   按股票 rolling z-score 列（如成交金额）直接用原值；其余按日横截面
    STD_FLOOR_MAX = 0.01
    STD_FLOOR_MIN = 1e-12
    dt_series = df_train.loc[common_idx, 'dt']
    market_cols = [c for c in global_scale_alpha_cols(valid_exprs) if c in X_train.columns]
    rolling_cols = [c for c in rolling_scale_alpha_cols(valid_exprs) if c in X_train.columns]
    regime_cols = [c for c in market_regime_alpha_cols(valid_exprs) if c in X_train.columns]
    per_stock_roll_cols = [c for c in per_stock_rolling_alpha_cols(valid_exprs) if c in X_train.columns]
    cs_cols = [c for c in X_train.columns if c not in market_cols and c not in rolling_cols and c not in per_stock_roll_cols]
    global_scale_columns = {}
    X_scaled = pd.DataFrame(index=X_train.index, columns=X_train.columns, dtype=np.float64)
    for c in market_cols:
        v = X_train[c].astype(np.float64)
        m = float(v.mean())
        s = float(v.std())
        if not np.isfinite(s) or s == 0:
            s = 1.0
        X_scaled[c] = ((v - m) / s).values
        global_scale_columns[c] = {'mean': m, 'std': s}
    if rolling_cols:
        roll_part = apply_rolling_scale_columns(
            X_train[rolling_cols], rolling_cols, dt_series,
            window=ROLLING_SCALE_WINDOW,
            min_periods=ROLLING_SCALE_MIN_PERIODS,
        )
        X_scaled[rolling_cols] = roll_part.values
    # 按股票 rolling z-score 列：直接用原值（已在 add_extra_factors 里标准化）
    if per_stock_roll_cols:
        X_scaled[per_stock_roll_cols] = X_train[per_stock_roll_cols].values
    parts = []
    if market_cols:
        parts.append(f"全样本 {len(market_cols)} 列")
    if rolling_cols:
        parts.append(f"rolling{ROLLING_SCALE_WINDOW} {len(rolling_cols)} 列")
        if regime_cols:
            parts.append(f"含市场 regime {len(regime_cols)} 列")
    if per_stock_roll_cols:
        parts.append(f"按股票 rolling {len(per_stock_roll_cols)} 列（成交金额等）")
    if cs_cols:
        parts.append(f"按日横截面 {len(cs_cols)} 列")
    print(f"  标准化: {'；'.join(parts)}")
    if cs_cols:
        X_tmp = X_train[cs_cols].copy().astype(float)
        X_tmp['_dt'] = dt_series.values
        mean_by_dt = X_tmp.groupby('_dt')[cs_cols].mean().replace([np.inf, -np.inf], np.nan).fillna(0)
        std_by_dt = X_tmp.groupby('_dt')[cs_cols].std().replace(0, 1).replace(np.nan, 1)
        std_by_dt = std_by_dt.replace([np.inf, -np.inf], np.nan).fillna(1)
        std_floor = np.maximum(STD_FLOOR_MIN, np.minimum(STD_FLOOR_MAX, std_by_dt.values))
        std_by_dt = pd.DataFrame(
            np.maximum(std_by_dt.values, std_floor),
            index=std_by_dt.index, columns=std_by_dt.columns
        ).clip(upper=1e10)
        mean_arr = mean_by_dt.reindex(dt_series.values).values.astype(np.float64)
        std_arr = std_by_dt.reindex(dt_series.values).values.astype(np.float64)
        std_arr = np.where(np.isfinite(std_arr) & (np.abs(std_arr) >= STD_FLOOR_MIN), std_arr, 1.0)
        part = (X_train[cs_cols].values.astype(np.float64) - mean_arr) / std_arr
        X_scaled[cs_cols] = part
    X_scaled = X_scaled.astype(np.float64).fillna(0)
    # ④ 加常数项，lstsq 求线性回归系数
    X_with_const = np.column_stack([np.ones(len(X_scaled)), X_scaled.values])
    coef, *_ = np.linalg.lstsq(X_with_const, y_aligned.values, rcond=None)
    intercept = float(coef[0])
    coef = coef[1:]
    print(f"  截距: {intercept:.6f}, 系数: {len(coef)} 个")

    # 4.5 计算融合因子 IC（日均横截面 Spearman 相关）
    fused = X_scaled.values @ coef + intercept
    ic_df = df_train.loc[common_idx, ['dt', '代码']].copy()
    ic_df['fused'] = fused
    ic_df['future_return'] = y_aligned.values
    ic_df = ic_df.dropna(how='any')
    daily_ic_list = []  # [(dt, ic), ...]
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
    # 按年份输出 IC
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

    # 5. 保存（factor_values 含全部日期，供预测使用）
    print("\n[5/5] 保存到 factor_cache...")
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
        rolling_scale_columns=rolling_cols if rolling_cols else None,
        index_residualize_meta=index_residualize_meta,
        model_feature_columns=model_cols,
        sector_post_filter=sector_post_filter_cfg.to_dict(),
        per_stock_rolling_columns=per_stock_roll_cols if per_stock_roll_cols else None,
    )
    print("\n" + "=" * 60)
    print("完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
