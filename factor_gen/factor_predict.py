#!/usr/bin/env python3
"""
加载 factor_cache 中的因子值与线性回归权重，预测第二天收益率。
默认预测最后一天；保存结果时每天只保留预测收益率最高的前 N 只股票。
预测结果保存到 data/ 目录下。

用法:
  python -m factor_gen.factor_predict                    # 默认最后 1 天，仅打印统计
  python -m factor_gen.factor_predict --out 结果.csv      # 预测最后一天、每天前5只，写入 CSV
  python -m factor_gen.factor_predict --last-days 5 --top 10 --out 结果.csv
  python -m factor_gen.factor_predict --last-months 6 --vol-lambda 0.5 --out 结果.csv
  python -m factor_gen.factor_predict --search-vol-lambda --last-months 6  # 搜索最优 λ（24 进程并行）
  python -m factor_gen.factor_predict --search-vol-lambda --search-workers 8  # 指定 8 进程
  python -m factor_gen.factor_predict --start-date 2026-01-06 --end-date 2026-02-09 --out 结果.csv  # 固定日期区间
  python -m factor_gen.factor_predict --future-days 3 --top 5 --out 结果.csv  # 计算未来3日前5只股票收益率

  python3 factor_predict.py --last-days 25 --top 5 --out data/linear.csv  --vol-lambda   0.23 0.06    0.34 

  --start-date 2026-01-06 --end-date 2026-02-09 

  python3 factor_predict.py --last-days 25 --top 5 --out data/linear.csv --search-vol-lambda --future-days 1

  python3 factor_predict.py --last-days 25 --top 5 --out data/linear.csv --vol-lambda 0.01 --future-days 1

  python3 factor_gen/factor_predict.py  --top 5 --start-date 2025-01-01  --end-date 2026-12-31 --vol-lambda 0 --future-days 1 --out data/predict_csi300_linear.csv --universe csi300

  python3 factor_predict.py  --top 5 --start-date 2025-01-01  --end-date 2025-12-31 --vol-lambda 0  --future-days 1  --out data/predict_linear.csv
  
  python3 factor_predict.py  --top 5 --start-date 2025-01-01  --end-date 2025-12-31 --search-vol-lambda  --future-days 1   --search-workers 12


"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import json
import argparse
import pandas as pd
import numpy as np
from multiprocessing import Pool

# 让 jq_common（位于 data_daily/）在直接运行本脚本时也可导入，
# 否则 universe_factor_paths 静默失败会导致 cache_dir 回退到 csi800 的 factor_cache。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_daily"))

try:
    from factor_gen.industry_neutralize import get_industry_for_df
except ImportError:
    from industry_neutralize import get_industry_for_df

try:
    from jq_common import universe_factor_paths
except ImportError:
    universe_factor_paths = None


def _resolve_universe(args) -> str:
    import os
    return getattr(args, "universe", None) or os.environ.get("ALPHA_UNIVERSE", "csi800")

FACTOR_CACHE_DIR = 'factor_cache'

# 涨跌停/停牌过滤：True=启用（剔除信号日 T 涨跌停/停牌），False=禁用
FILTER_UNBUYABLE = True

# Regime-aware 因子权重乘数（按状态×风格类别）
# bull: 动量加权，均值回归降权；sideways: 均值回归加权，动量降权；bear: 空仓（不查表）
REGIME_WEIGHT_MULTIPLIER = {
    'bull':       {'momentum': 1.2, 'mean_reversion': 0.5, 'volatility': 0.8, 'volume_price': 1.0, 'liquidity': 1.0, 'fundamental': 1.0, 'other': 0.8},
    'sideways':   {'momentum': 0.6, 'mean_reversion': 1.3, 'volatility': 1.0, 'volume_price': 1.0, 'liquidity': 1.0, 'fundamental': 1.0, 'other': 1.1},
}


def load_regime_data(cache_dir: str) -> pd.DataFrame | None:
    """加载 market_regime_daily.csv，返回 (dt, regime, top_n) DataFrame。"""
    path = os.path.join(cache_dir, 'market_regime_daily.csv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, encoding='utf-8-sig')
    df['dt'] = pd.to_datetime(df['dt']).dt.normalize()
    return df


def load_category_map(cache_dir: str) -> dict:
    """加载 factor_category_map.csv，返回 {factor_name: category}。"""
    path = os.path.join(cache_dir, 'factor_category_map.csv')
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, encoding='utf-8-sig')
    return dict(zip(df['factor'], df['category']))


def build_regime_aware_predictor(predict_fn, name_map: dict, category_map: dict):
    """包装 predict_fn，按日期 regime 调整 coef。

    返回新函数 regime_predict(factor_df) -> pd.Series。
    对每个因子 i：adjusted_coef[i] = coef[i] × multiplier[regime][category[factor_i]]
    bear 状态由调用方（run_prediction）跳过，这里不处理。
    """
    base_coef = predict_fn.coef.copy()
    intercept = predict_fn.intercept
    coef_cols = predict_fn.coef_cols

    # 预建 coef 索引 → category 的映射（coef_cols 是 alpha_1/alpha_2，需转 alpha192）
    idx_to_category = []
    for col in coef_cols:
        factor_name = name_map.get(col, col)  # alpha_1 -> alpha192
        idx_to_category.append(category_map.get(factor_name, 'other'))

    # 预计算每个 regime 的调整后 coef
    adjusted_coefs = {}
    for regime, mult_dict in REGIME_WEIGHT_MULTIPLIER.items():
        adj = base_coef.copy()
        for i, cat in enumerate(idx_to_category):
            adj[i] *= mult_dict.get(cat, 1.0)
        adjusted_coefs[regime] = adj

    def regime_predict(factor_df: pd.DataFrame, regime: str) -> pd.Series:
        X_model = predict_fn.prepare(factor_df)
        coef = adjusted_coefs.get(regime, base_coef)
        pred = X_model.values @ coef + intercept
        return pd.Series(pred, index=factor_df.index)

    regime_predict.adjusted_coefs = adjusted_coefs
    regime_predict.base_coef = base_coef
    return regime_predict


# ===== 方案 B（MASTER 风格）：市场引导门控 =====
# 用学习到的门控网络根据市场状态向量 m_t 动态生成各类别权重，
# 温和乘到固定 coef 上做调节：pred = X @ (coef * gate[cat_i]) + intercept
def build_gate_predictor(predict_fn, gate_weights: dict, msv_df: pd.DataFrame):
    """包装 predict_fn，用温和门控调节固定 coef（coef 全局主导）。

    gate_weights: gate_train.py 输出的 {W, b, cat_idx, features, categories, gate_scale, mode}
    msv_df: build_market_state_vector.py 输出的 market_state_vector.csv（含 dt + 特征列）
    返回 gate_predict(factor_df) -> pd.Series，签名与 predict_fn 一致（单参数）。

    流程：
      1. predict_fn.prepare() 得到 135 维 z-score
      2. 门控 gate = 1 + gate_scale * tanh(m_t @ W + b), 范围 [1-scale, 1+scale]
      3. 按类别展开到 135 维：gate_per_factor[i] = gate[cat_i]
      4. pred = X @ (coef * gate_per_factor) + intercept  （coef 主导，门控温和调节）
    """
    W = np.array(gate_weights['W'], dtype=np.float64)      # (D, n_cats)
    b = np.array(gate_weights['b'], dtype=np.float64)      # (n_cats,)
    cat_idx = np.array(gate_weights['cat_idx'], dtype=np.int64)  # (n_coef,)
    feats = gate_weights['features']
    GATE_SCALE = float(gate_weights.get('gate_scale', 0.5))
    base_coef = predict_fn.coef.astype(np.float64)
    intercept = float(predict_fn.intercept)

    msv = msv_df.copy()
    msv['dt'] = pd.to_datetime(msv['dt']).dt.normalize()
    msv = msv.set_index('dt')
    # 预计算所有日期的 gate（向量化）—— 温和门控: gate = 1 + scale*tanh(M@W + b)
    M = msv[feats].values.astype(np.float64)              # (n_days, D)
    gate_all = 1.0 + GATE_SCALE * np.tanh(M @ W + b)        # (n_days, 6), 范围 [1-scale, 1+scale]
    gate_per_day = gate_all[:, cat_idx]                     # (n_days, n_coef) 按类别展开
    gate_lookup = dict(zip(msv.index, gate_per_day))

    def gate_predict(factor_df: pd.DataFrame) -> pd.Series:
        X_model = predict_fn.prepare(factor_df)
        d = pd.Timestamp(factor_df['dt'].iloc[0]).normalize()
        gpf = gate_lookup.get(d)
        if gpf is None:
            gpf = np.ones(len(base_coef))  # fallback: 无市场状态时退回纯线性
        coef_adj = base_coef * gpf
        pred = X_model.values @ coef_adj + intercept
        return pd.Series(pred, index=factor_df.index)

    gate_predict.prepare = predict_fn.prepare
    gate_predict.coef = predict_fn.coef
    gate_predict.intercept = predict_fn.intercept
    gate_predict.coef_cols = predict_fn.coef_cols
    gate_predict.gate_lookup = gate_lookup
    return gate_predict


# ===== 方案 B：类别聚合（不依赖 coef） =====
# regime 直接控制 7 个类别的权重，类别内因子等权平均 z-score
REGIME_CATEGORY_WEIGHT = {
    'bull':       {'momentum': 0.35, 'mean_reversion': 0.15, 'volatility': 0.10, 'volume_price': 0.20, 'liquidity': 0.10, 'fundamental': 0.05, 'other': 0.05},
    'sideways':   {'momentum': 0.15, 'mean_reversion': 0.35, 'volatility': 0.10, 'volume_price': 0.20, 'liquidity': 0.10, 'fundamental': 0.05, 'other': 0.05},
}


def build_category_aggregate_predictor(predict_fn, name_map: dict, category_map: dict):
    """方案 B：不使用 coef，按类别聚合因子 z-score，regime 直接控制类别权重。

    流程：
      1. 用 predict_fn.prepare() 得到标准化 z-score（与训练时一致的标准化）
      2. 把 135 个因子按 category_map 分组
      3. 类别内等权平均 → 各类别得分
      4. pred = Σ(weight[regime][c] × score_c)

    返回函数 category_predict(factor_df, regime) -> pd.Series
    bear 状态由调用方跳过，这里不处理。
    """
    coef_cols = predict_fn.coef_cols  # alpha_1, alpha_2, ... (标准化后的列)

    # 预建 coef_col → category 映射
    col_to_category = {}
    for col in coef_cols:
        factor_name = name_map.get(col, col)  # alpha_1 -> alpha192
        col_to_category[col] = category_map.get(factor_name, 'other')

    # 按类别分组列索引（加速）
    category_cols = {}
    for col, cat in col_to_category.items():
        category_cols.setdefault(cat, []).append(col)

    def category_predict(factor_df: pd.DataFrame, regime: str) -> pd.Series:
        X_model = predict_fn.prepare(factor_df)  # 标准化后的 z-score
        weights = REGIME_CATEGORY_WEIGHT.get(regime, REGIME_CATEGORY_WEIGHT['sideways'])

        # 类别内等权平均 z-score
        category_scores = pd.Series(0.0, index=factor_df.index)
        total_weight = 0.0
        for cat, cols in category_cols.items():
            w = weights.get(cat, 0.0)
            if w == 0 or not cols:
                continue
            available_cols = [c for c in cols if c in X_model.columns]
            if not available_cols:
                continue
            cat_score = X_model[available_cols].mean(axis=1)
            category_scores += w * cat_score
            total_weight += w
        # 归一化（防止某些类别无数据导致权重不足）
        if total_weight > 0:
            category_scores = category_scores / total_weight
        return category_scores

    category_predict.category_cols = category_cols
    category_predict.regime_weights = REGIME_CATEGORY_WEIGHT
    return category_predict


def load_unbuyable_stocks(data_csv: str, dates: list) -> dict:
    """T 日信号日可投资池过滤：仅剔除 T 日当天涨跌停/停牌的票，不用 T+1 行情。

    例：3/1 14:45 跑尾盘流程 → 剔除 3/1 收盘涨跌停/停牌；3/2 才涨停的持仓票不受影响。
    返回 {dt: set(代码)}，key 为信号日 T。"""
    if not os.path.exists(data_csv):
        return {}
    try:
        df = pd.read_csv(data_csv, encoding='utf-8-sig', low_memory=False)
    except Exception:
        return {}
    if '代码' not in df.columns or '涨跌幅(%)' not in df.columns:
        return {}
    date_col = 'dt' if 'dt' in df.columns else '时间'
    cols = ['代码', '涨跌幅(%)', date_col]
    if '成交量(万股)' in df.columns:
        cols.append('成交量(万股)')
    if '换手率(%)' in df.columns:
        cols.append('换手率(%)')
    df = df[cols].copy()
    df = df.rename(columns={date_col: 'dt'})
    df['dt'] = pd.to_datetime(df['dt'].astype(str).str[:10])
    pct = df['涨跌幅(%)'].astype(str).str.replace('%', '', regex=False).str.replace(',', '')
    df['_pct'] = pd.to_numeric(pct, errors='coerce')
    agg_parts = [df.groupby(['dt', '代码'], as_index=False).agg(_pct_min=('_pct', 'min'), _pct_max=('_pct', 'max'))]
    if '成交量(万股)' in df.columns:
        df['_vol'] = pd.to_numeric(df['成交量(万股)'], errors='coerce').fillna(0)
        agg_parts.append(df.groupby(['dt', '代码'], as_index=False)['_vol'].max().rename(columns={'_vol': '_vol'}))
    if '换手率(%)' in df.columns:
        turn_raw = df['换手率(%)'].astype(str).str.replace('%', '', regex=False)
        df['_turn'] = pd.to_numeric(turn_raw, errors='coerce').fillna(0)
        agg_parts.append(df.groupby(['dt', '代码'], as_index=False)['_turn'].max().rename(columns={'_turn': '_turn'}))
    agg_df = agg_parts[0]
    for part in agg_parts[1:]:
        agg_df = agg_df.merge(part, on=['dt', '代码'], how='left')
    code_str = agg_df['代码'].astype(str)
    gem_sci = code_str.str.startswith(('688', '300', '301'))
    bse = code_str.str.match(r'^[48]')
    main_board = ~gem_sci & ~bse
    # 涨跌停：仅用当日涨跌幅（不受 CSV 复权价影响）；涨停看 max、跌停看 min
    limit_up = (
        (gem_sci & (agg_df['_pct_max'] >= 19.9))
        | (bse & (agg_df['_pct_max'] >= 29.9))
        | (main_board & (agg_df['_pct_max'] >= 9.9))
    )
    limit_down = (
        (gem_sci & (agg_df['_pct_min'] <= -19.9))
        | (bse & (agg_df['_pct_min'] <= -29.9))
        | (main_board & (agg_df['_pct_min'] <= -9.9))
    )
    suspended = pd.Series(False, index=agg_df.index)
    if '_vol' in agg_df.columns:
        suspended = suspended | (agg_df['_vol'] <= 0)
    if '_turn' in agg_df.columns:
        suspended = suspended | (agg_df['_turn'] <= 0)
    unbuyable = agg_df[limit_up | limit_down | suspended][['dt', '代码']].drop_duplicates()
    date_set = {pd.Timestamp(d).normalize() for d in dates}
    result = {}
    for dt in date_set:
        codes = set(unbuyable[unbuyable['dt'] == dt]['代码'].astype(str).tolist())
        if codes:
            result[dt] = codes
    return result


def compute_future_return_nd(data_csv: str, n_days: int) -> pd.DataFrame:
    """从行情 CSV 计算未来 n 日收益率 (close_t+n / close_t - 1)，返回 (dt, 代码, future_return_nd)"""
    df = pd.read_csv(data_csv, encoding='utf-8-sig', low_memory=False)
    date_col = 'dt' if 'dt' in df.columns else '时间'
    df = df[['代码', '收盘价(元)', date_col]].rename(columns={date_col: 'dt'})
    df['dt'] = pd.to_datetime(df['dt'].astype(str).str[:10])
    df['收盘价(元)'] = pd.to_numeric(df['收盘价(元)'], errors='coerce')
    df = df.sort_values(['代码', 'dt'])
    df['close_future'] = df.groupby('代码')['收盘价(元)'].shift(-n_days)
    df['future_return_nd'] = df['close_future'] / df['收盘价(元)'] - 1
    return df[['dt', '代码', 'future_return_nd']].dropna(subset=['future_return_nd'])


from index_data import index_data_path, load_index_pct
from stock_data import stock_data_path


def _get_factor_values_path(cache_dir: str) -> tuple:
    """返回 (path, format)，format 为 'parquet' 或 'csv'"""
    parquet_path = os.path.join(cache_dir, 'factor_values.parquet')
    csv_path = os.path.join(cache_dir, 'factor_values.csv')
    if os.path.exists(parquet_path):
        return parquet_path, 'parquet'
    if os.path.exists(csv_path):
        return csv_path, 'csv'
    raise FileNotFoundError(f"因子值文件不存在: {parquet_path} 或 {csv_path}，请先运行 factor_train")


def load_factor_values(cache_dir: str) -> pd.DataFrame:
    """加载因子值文件，优先 parquet（更快），其次 csv"""
    path, fmt = _get_factor_values_path(cache_dir)
    if fmt == 'parquet':
        return pd.read_parquet(path)
    return pd.read_csv(path, encoding='utf-8-sig')


def load_scaling_params(cache_dir: str) -> dict:
    """加载标准化参数 scaling_params.csv，返回 {列名: (mean, std)}"""
    path = os.path.join(cache_dir, 'scaling_params.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"标准化参数文件不存在: {path}")
    df = pd.read_csv(path, encoding='utf-8-sig')
    return dict(zip(df['column'], zip(df['mean'], df['std'])))


def load_scaling_params_per_stock(cache_dir: str) -> pd.DataFrame:
    """加载按股票标准化参数 scaling_params_per_stock.parquet/csv，返回 DataFrame(代码, alpha_*_mean, alpha_*_std)"""
    parquet_path = os.path.join(cache_dir, 'scaling_params_per_stock.parquet')
    csv_path = os.path.join(cache_dir, 'scaling_params_per_stock.csv')
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path, encoding='utf-8-sig')
    raise FileNotFoundError(f"按股票标准化参数不存在: {parquet_path} 或 {csv_path}")


def load_alpha_names(cache_dir: str) -> dict:
    """从 alpha_expressions.json 加载 alpha_idx -> 原始名称 映射，如 alpha_0 -> alpha192"""
    path = os.path.join(cache_dir, 'alpha_expressions.json')
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            exprs = json.load(f)
        return {f'alpha_{e["alpha_idx"]}': e['expression'] for e in exprs if 'alpha_idx' in e and 'expression' in e}
    except Exception:
        return {}


def load_linear_weights(cache_dir: str) -> dict:
    """加载线性回归权重 linear_weights.json"""
    path = os.path.join(cache_dir, 'linear_weights.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"线性回归权重文件不存在: {path}，请先运行 factor_train 或 factor_train_linear")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_rolling_weights(cache_dir: str, model: str = "linear") -> dict | None:
    """加载滚动训练权重。model=xgb 读 rolling_weights_xgb.json，否则 rolling_weights.json。"""
    fname = "rolling_weights_xgb.json" if model == "xgb" else "rolling_weights.json"
    path = os.path.join(cache_dir, fname)
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_rolling_predictor(
    rolling_weights: dict,
    scaling_params: dict,
    name_map: dict | None = None,
):
    """滚动预测：每个预测日 d 用 cohort_date<=d 的最近一个 cohort 的 coef/标准化做预测。
    标准化与生产 build_linear_predictor(daily_cross_section) 完全一致：
      - global_scale_columns 中的列用该 cohort 训练窗口 mean/std
      - 其余入选列按日横截面 z-score
    返回 predict(factor_df)->pd.Series，附带 .prepare/.coef/.intercept/.coef_cols（取最新 cohort，供 SHAP 等元信息使用）。
    """
    cohorts = rolling_weights.get('cohorts', [])
    if not cohorts:
        raise ValueError("rolling_weights.json 无 cohort")
    cohorts = sorted(cohorts, key=lambda c: c['cohort_date'])
    cohort_dates = [pd.Timestamp(c['cohort_date']) for c in cohorts]
    # 每个 cohort 构建一个 predict_fn（复用生产 prepare 逻辑）
    cohort_fns = {}
    for c in cohorts:
        lp = {
            'coef': c['coef'],
            'intercept': c['intercept'],
            'scale_mode': c.get('scale_mode', 'daily_cross_section'),
            'global_scale_columns': c.get('global_scale_columns') or {},
            'rolling_scale_columns': c.get('rolling_scale_columns') or [],
            'per_stock_rolling_columns': [],
            'rolling_scale_window': 20,
            'rolling_scale_min_periods': 10,
            'model_feature_columns': c.get('model_feature_columns') or [],
        }
        fn, _ = build_linear_predictor(scaling_params, lp, None, None, name_map)
        cohort_fns[pd.Timestamp(c['cohort_date'])] = (fn, c)

    latest_date = cohort_dates[-1]
    latest_fn, latest_c = cohort_fns[latest_date]
    all_alpha_cols = sorted(
        [c for c in scaling_params if c.startswith('alpha_') and c[6:].isdigit()],
        key=lambda x: int(x.split('_')[1])
    )

    def active_cohort(d):
        d = pd.Timestamp(d).normalize()
        # 找 cohort_date <= d 的最近一个
        pick = None
        for cd in cohort_dates:
            if cd <= d:
                pick = cd
            else:
                break
        if pick is None:
            pick = cohort_dates[0]  # 早于首个 cohort 时用首个
        return pick

    def predict(factor_df: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=factor_df.index, dtype=float)
        for d, group in factor_df.groupby('dt'):
            cd = active_cohort(d)
            fn, _ = cohort_fns[cd]
            out.loc[group.index] = fn(group).values
        return out

    # 元信息（用最新 cohort，仅供 SHAP/打印等下游使用；逐日实际 coef 不同）
    predict.prepare = latest_fn.prepare
    predict.coef = latest_fn.coef
    predict.intercept = latest_fn.intercept
    predict.coef_cols = latest_fn.coef_cols
    predict.cohort_fns = cohort_fns
    predict.active_cohort = active_cohort
    return predict, all_alpha_cols


def _load_xgb_booster(path: str):
    try:
        import xgboost as xgb
    except ImportError as e:
        raise ImportError("请安装 xgboost: pip install xgboost") from e
    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"nthread": 1})
    return booster


def build_rolling_xgb_predictor(
    rolling_weights: dict,
    scaling_params: dict,
    cache_dir: str,
    name_map: dict | None = None,
):
    """滚动 XGB 预测：标准化与线性 rolling 相同，拟合器用各 cohort 的 booster。"""
    import xgboost as xgb
    cohorts = rolling_weights.get('cohorts', [])
    if not cohorts:
        raise ValueError("rolling_weights_xgb.json 无 cohort")
    cohorts = sorted(cohorts, key=lambda c: c['cohort_date'])
    cohort_dates = [pd.Timestamp(c['cohort_date']) for c in cohorts]
    cohort_fns = {}
    for c in cohorts:
        cols = list(c.get('model_feature_columns') or [])
        if not cols:
            raise ValueError(f"cohort {c.get('cohort_date')} 无 model_feature_columns")
        rel = c.get("model_file")
        if not rel:
            raise ValueError(f"cohort {c.get('cohort_date')} 无 model_file")
        booster_path = rel if os.path.isabs(rel) else os.path.join(cache_dir, rel)
        if not os.path.exists(booster_path):
            raise FileNotFoundError(f"XGB booster 不存在: {booster_path}")
        booster = _load_xgb_booster(booster_path)
        lp = {
            'coef': [0.0] * len(cols),
            'intercept': 0.0,
            'scale_mode': c.get('scale_mode', 'daily_cross_section'),
            'global_scale_columns': c.get('global_scale_columns') or {},
            'rolling_scale_columns': c.get('rolling_scale_columns') or [],
            'per_stock_rolling_columns': [],
            'rolling_scale_window': 20,
            'rolling_scale_min_periods': 10,
            'model_feature_columns': cols,
        }
        lin_fn, _ = build_linear_predictor(scaling_params, lp, None, None, name_map)

        def _make_fn(prepare, bst, feat_names):
            def predict_one(factor_df: pd.DataFrame) -> pd.Series:
                X_model = prepare(factor_df)
                dmat = xgb.DMatrix(X_model.values, feature_names=feat_names)
                pred = bst.predict(dmat)
                return pd.Series(pred, index=factor_df.index)
            predict_one.prepare = prepare
            predict_one.coef = np.zeros(len(feat_names))
            predict_one.intercept = 0.0
            predict_one.coef_cols = feat_names
            predict_one.booster = bst
            return predict_one
        cohort_fns[pd.Timestamp(c['cohort_date'])] = (_make_fn(lin_fn.prepare, booster, cols), c)

    latest_date = cohort_dates[-1]
    latest_fn, latest_c = cohort_fns[latest_date]
    all_alpha_cols = sorted(
        [c for c in scaling_params if c.startswith('alpha_') and c[6:].isdigit()],
        key=lambda x: int(x.split('_')[1])
    )

    def active_cohort(d):
        d = pd.Timestamp(d).normalize()
        pick = None
        for cd in cohort_dates:
            if cd <= d:
                pick = cd
            else:
                break
        if pick is None:
            pick = cohort_dates[0]
        return pick

    def predict(factor_df: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=factor_df.index, dtype=float)
        for d, group in factor_df.groupby('dt'):
            cd = active_cohort(d)
            fn, _ = cohort_fns[cd]
            out.loc[group.index] = fn(group).values
        return out

    predict.prepare = latest_fn.prepare
    predict.coef = latest_fn.coef
    predict.intercept = latest_fn.intercept
    predict.coef_cols = latest_fn.coef_cols
    predict.cohort_fns = cohort_fns
    predict.active_cohort = active_cohort
    predict.model_type = "xgb"
    return predict, all_alpha_cols


def load_alpha_families(cache_dir: str) -> dict:
    """从 alpha_expressions.json 加载 alpha_idx -> 主族(单标签) 映射，如 alpha_0 -> 'VP'。
    用 primary_family 字段(单标签)保证 SHAP 按族聚合后精确可加。
    需要 factor_train_raw 已把 family/primary_family 字段注入 alpha_expressions.json。"""
    path = os.path.join(cache_dir, 'alpha_expressions.json')
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            exprs = json.load(f)
        out = {}
        for e in exprs:
            if 'alpha_idx' in e and 'primary_family' in e:
                out[f'alpha_{e["alpha_idx"]}'] = e['primary_family']
        return out
    except Exception:
        return {}


def compute_family_shap(factor_df: pd.DataFrame, picks_df: pd.DataFrame,
                          predict_fn, family_map: dict, top_k: int) -> pd.DataFrame:
    """对每个 alpha_ 特征计算线性 SHAP 并按语义族汇总。
    关键: 用【全市场 factor_df】调用 predict_fn.prepare 得到与实际预测完全一致的
    横截面标准化(若只用 top_k 子集,mean/std 会偏,导致 model_raw_pred ≠ predicted_future_return)。
    线性模型 + 每日横截面基准: SHAP_j = (scaled_x_ij - day_mean_j) * coef_j
    每只股票: model_raw_pred = intercept + Σ scaled_j*coef_j；
              baseline = 当日全市场 model_raw_pred 均值 = intercept + day_mean@coef；
              Σ SHAP_j = model_raw_pred - baseline （精确恒等）。
    只输出 picks_df 里被选中的(每天 top_k)那些行。
    返回: dt, 代码, predicted_future_return, model_raw_pred, baseline_day_avg,
          各族_贡献, 各族_最强因子, 主推族。
    """
    import numpy as np
    if factor_df.empty or predict_fn is None or picks_df is None or picks_df.empty:
        return pd.DataFrame()
    coef = np.asarray(predict_fn.coef, dtype=float)
    intercept = float(predict_fn.intercept)
    coef_cols = list(predict_fn.coef_cols)
    if len(coef) != len(coef_cols):
        return pd.DataFrame()
    # 族规模(每族因子数)——用于人均贡献标准化,消除"人多势众"偏差
    fam_size = {}
    for c in coef_cols:
        fam = family_map.get(c, 'OTHER')
        fam_size[fam] = fam_size.get(fam, 0) + 1
    # 只取 picks 涉及的日期(避免对全历史做 prepare,提速且足够)
    pick_dts = set(pd.to_datetime(picks_df['dt']).dt.normalize().unique())
    factor_df = factor_df[pd.to_datetime(factor_df['dt']).dt.normalize().isin(pick_dts)].copy()
    if factor_df.empty:
        return pd.DataFrame()
    # 1) 在【全市场(仅相关日期)】上算 prepare → 与实际 predict 一致的标准化
    scaled = predict_fn.prepare(factor_df)
    if scaled is None or scaled.empty:
        return pd.DataFrame()
    scaled = scaled.reindex(factor_df.index)
    scaled_arr = scaled.values              # (n_all, n_feat)
    model_raw = scaled_arr @ coef + intercept  # (n_all,)
    full = factor_df[['dt', '代码']].copy()
    full['dt'] = pd.to_datetime(full['dt']).dt.normalize()
    full['_raw'] = model_raw
    full['_pos'] = np.arange(len(full))      # 在 scaled_arr 中的行号
    # 2) 每日全市场 day_mean → SHAP
    day_mean_map = {}
    shap_mat = np.zeros_like(scaled_arr)
    for dt, g in full.groupby('dt'):
        pos = g['_pos'].values.astype(int)
        dm = scaled_arr[pos].mean(axis=0)
        day_mean_map[dt] = dm
        shap_mat[pos] = (scaled_arr[pos] - dm) * coef
    # 3) 只取被选中的 picks
    picks = picks_df[['dt', '代码', 'predicted_future_return']].copy()
    picks['dt'] = pd.to_datetime(picks['dt']).dt.normalize()
    picks['代码'] = picks['代码'].astype(str)
    full['代码'] = full['代码'].astype(str)
    picks = picks.merge(full[['dt', '代码', '_raw', '_pos']], on=['dt', '代码'], how='left')
    picks = picks.dropna(subset=['_pos'])
    rows = []
    for _, r in picks.iterrows():
        pos = int(r['_pos'])
        shap_i = shap_mat[pos]
        dt = r['dt']
        baseline = float(day_mean_map[dt] @ coef + intercept)
        fam_sum = {}
        fam_top = {}
        for j, c in enumerate(coef_cols):
            fam = family_map.get(c, 'OTHER')
            v = float(shap_i[j])
            fam_sum[fam] = fam_sum.get(fam, 0.0) + v
            if fam not in fam_top or abs(v) > abs(fam_top[fam][1]):
                fam_top[fam] = (c, v)
        rec = {
            'dt': pd.Timestamp(dt).date(),
            '代码': str(r['代码']),
            'predicted_future_return': float(r['predicted_future_return']),
            'model_raw_pred': float(r['_raw']),
            'baseline_day_avg': baseline,
        }
        for fam, v in fam_sum.items():
            rec[f'{fam}_贡献'] = round(v, 6)
            # 人均贡献 = 族SHAP总和 / 族因子数(消除族规模偏差)
            sz = fam_size.get(fam, 1)
            rec[f'{fam}_人均'] = round(v / sz, 6) if sz else 0.0
        for fam, (c, v) in fam_top.items():
            rec[f'{fam}_最强因子'] = c
        rows.append(rec)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    fam_cols = [c for c in out.columns if c.endswith('_贡献')]
    per_cols = [c for c in out.columns if c.endswith('_人均')]
    if fam_cols:
        # 主推族判定:按【原始贡献总和】(真实推动量)排序,
        # 显著主推(第一名>第二名×1.3 且>0)否则"混合"——避免赢家通吃夸大主导性。
        # 人均列仅作透明展示(让用户看到族规模效应),不参与主推族判定
        # (人均会过度偏向小族,使规模/估值等非价量族通吃,反而更不可验证)。
        def decide_main(row):
            vals = [(c.replace('_贡献', ''), row[c]) for c in fam_cols]
            vals = [(f, v) for f, v in vals if np.isfinite(v)]
            if not vals:
                return 'OTHER'
            vals.sort(key=lambda x: -x[1])
            top1_f, top1_v = vals[0]
            if top1_v <= 0:
                return '无明显主推'
            if len(vals) == 1:
                return top1_f
            top2_f, top2_v = vals[1]
            if top2_v <= 0:
                return top1_f
            if top1_v > 1.3 * top2_v:
                return top1_f
            return f'混合({top1_f}/{top2_f})'
        out['主推族'] = out.apply(decide_main, axis=1)
    return out


def load_index_residualize_betas(cache_dir: str) -> pd.DataFrame | None:
    """加载训练时保存的每股指数回归系数 index_residualize_betas.csv。"""
    path = os.path.join(cache_dir, 'index_residualize_betas.csv')
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, encoding='utf-8-sig')
        if '代码' not in df.columns or 'b1' not in df.columns:
            return None
        df['代码'] = df['代码'].astype(str)
        keep = ['代码', 'b1']
        if 'b0' in df.columns:
            keep = ['代码', 'b0', 'b1']
        return df[keep].drop_duplicates(subset=['代码'], keep='first')
    except Exception:
        return None


def build_linear_predictor(
    scaling_params: dict,
    linear_params: dict,
    scaling_params_per_stock: pd.DataFrame = None,
    rolling_history_df: pd.DataFrame | None = None,
    name_map: dict | None = None,
):
    """构建预测函数：y_pred = (X - mean) / std @ coef + intercept
    scale_mode='per_stock' 时，按股票使用 scaling_params_per_stock；否则使用 scaling_params 的全局参数。
    rolling_history_df: 含完整历史因子值，用于板块宽表 rolling z-score（与 factor_train_raw 训练一致）。"""
    coef = np.array(linear_params['coef'])
    intercept = float(linear_params['intercept'])
    scale_mode = linear_params.get('scale_mode', 'global')
    rolling_cols = list(linear_params.get('rolling_scale_columns') or [])
    per_stock_rolling_cols = list(linear_params.get('per_stock_rolling_columns') or [])
    roll_window = int(linear_params.get('rolling_scale_window', 20))
    roll_min_periods = int(linear_params.get('rolling_scale_min_periods', 10))
    rolling_lookup = None
    if rolling_cols and rolling_history_df is not None:
        try:
            from factor_gen.factor_train_raw import build_rolling_scale_lookup
        except ImportError:
            from factor_train_raw import build_rolling_scale_lookup
        rolling_lookup = build_rolling_scale_lookup(
            rolling_history_df,
            rolling_cols,
            window=roll_window,
            min_periods=roll_min_periods,
        )
        if not rolling_lookup.empty:
            rolling_lookup = rolling_lookup.set_index(
                pd.to_datetime(rolling_lookup['dt']).dt.normalize()
            )
    alpha_cols = sorted(
        [c for c in scaling_params if c.startswith('alpha_') and c[6:].isdigit()],
        key=lambda x: int(x.split('_')[1])
    )
    try:
        from factor_train_raw import industry_onehot_columns_from_name_map
    except ImportError:
        from factor_gen.factor_train_raw import industry_onehot_columns_from_name_map
    onehot_cols = set(industry_onehot_columns_from_name_map(name_map or {}))
    model_cols = list(linear_params.get('model_feature_columns') or [])
    if model_cols:
        coef_cols = [c for c in model_cols if c in alpha_cols and c not in onehot_cols]
        exclude_cols = set(alpha_cols) - set(coef_cols)
        rolling_cols = [c for c in rolling_cols if c in coef_cols]
    else:
        coef_cols = [c for c in alpha_cols if c not in onehot_cols]
        exclude_cols = set(alpha_cols) - set(coef_cols)
    if len(coef) != len(coef_cols):
        raise ValueError(
            f"模型系数数 {len(coef)} 与特征列数 {len(coef_cols)} 不一致；"
            "若刚调整特征（如去掉行业 one-hot），请重新运行 factor_train_raw"
        )

    def prepare(factor_df: pd.DataFrame) -> pd.DataFrame:
        """返回送入线性模型的标准化特征矩阵（列顺序与 coef 一致）。"""
        X = factor_df[alpha_cols].astype(float).copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        if scale_mode == 'per_stock' and scaling_params_per_stock is not None and '代码' in factor_df.columns:
            # 按股票：向量化查表。未在训练集的股票用 fallback，避免 (X-0)/1=原始值 导致预测爆炸
            scale_df = scaling_params_per_stock.set_index('代码')
            codes = factor_df['代码'].astype(str)
            valid_cols = [c for c in alpha_cols if (c + '_mean') in scale_df.columns and (c + '_std') in scale_df.columns]
            if valid_cols:
                mean_cols = [c + '_mean' for c in valid_cols]
                std_cols = [c + '_std' for c in valid_cols]
                reindexed_mean = scale_df.reindex(codes)[mean_cols].values.astype(np.float64)
                reindexed_std = scale_df.reindex(codes)[std_cols].values.astype(np.float64)
                # 新股票 fallback：用训练集各股票 mean/std 的中位数
                fallback_mean = scale_df[mean_cols].median().values.astype(np.float64)
                fallback_std = scale_df[std_cols].median().values.astype(np.float64)
                # std 下限 0.01，避免除以极小 std 导致预测爆炸（原 1e-10 仍会放大 1e8 倍）
                STD_FLOOR = 0.01
                fallback_std = np.where(np.isfinite(fallback_std) & (np.abs(fallback_std) >= STD_FLOOR), fallback_std, 1.0)
                mean_arr = np.where(np.isfinite(reindexed_mean), reindexed_mean, fallback_mean)
                std_arr = np.where(np.isfinite(reindexed_std) & (np.abs(reindexed_std) >= STD_FLOOR), reindexed_std, fallback_std)
                X[valid_cols] = (X[valid_cols].values - mean_arr) / std_arr
        elif scale_mode == 'daily_cross_section':
            # 市场指数列：训练集估计的全样本 mean/std；市场 regime/板块宽表：rolling 时间序列 z-score；其余列按日横截面 z-score
            gscale = linear_params.get('global_scale_columns') or {}
            for c in alpha_cols:
                if c in gscale:
                    m = float(gscale[c]['mean'])
                    s = float(gscale[c]['std'])
                    if not np.isfinite(m):
                        m = 0.0
                    if not np.isfinite(s) or s == 0:
                        s = 1.0
                    X[c] = (X[c] - m) / s
            if rolling_cols and rolling_lookup is not None and 'dt' in factor_df.columns:
                dt_norm = pd.to_datetime(factor_df['dt']).dt.normalize()
                for c in rolling_cols:
                    if c not in X.columns:
                        continue
                    mapped = dt_norm.map(rolling_lookup[c] if c in rolling_lookup.columns else pd.Series(dtype=float))
                    X[c] = mapped.fillna(0.0).values
            daily_cols = [c for c in alpha_cols if c not in gscale and c not in rolling_cols and c not in per_stock_rolling_cols and c in coef_cols]
            STD_FLOOR_MAX = 0.01  # 大因子上限
            STD_FLOOR_MIN = 1e-12  # 避免除零
            if 'dt' in factor_df.columns:
                for dt, group in factor_df.groupby('dt'):
                    idx = group.index
                    if not daily_cols:
                        continue
                    X_sub = X.loc[idx, daily_cols]
                    # 向量化横截面 z-score(等价于逐列循环,快 ~100x)
                    m = X_sub.mean(axis=0)
                    s = X_sub.std(axis=0, ddof=1)
                    m = m.where(np.isfinite(m), 0.0).values
                    # 非有限或 0 → 1.0;再 clip 到 [1e-12, 1e10](与原 floor 逻辑等价)
                    s = s.where(np.isfinite(s) & (s != 0), 1.0)
                    s = s.clip(lower=STD_FLOOR_MIN, upper=1e10).values
                    X.loc[idx, daily_cols] = (X_sub.values - m) / s
            else:
                for c in daily_cols:
                    m = X[c].mean()
                    s = X[c].std()
                    if m is None or (isinstance(m, float) and not np.isfinite(m)):
                        m = 0.0
                    if s is None or s == 0 or not np.isfinite(s):
                        s = 1.0
                    s = float(s)
                    std_floor = max(STD_FLOOR_MIN, min(STD_FLOOR_MAX, s))
                    s = max(s, std_floor)
                    s = min(s, 1e10)
                    if not (np.isfinite(s) and np.abs(s) >= STD_FLOOR_MIN):
                        s = 1.0
                    X[c] = (X[c] - m) / s
        else:
            for c in alpha_cols:
                if c in scaling_params:
                    m, s = scaling_params[c]
                    try:
                        m = float(m) if m is not None and str(m).strip() != '' else 0.0
                    except (ValueError, TypeError):
                        m = 0.0
                    try:
                        s = float(s) if s is not None and str(s).strip() != '' else 1.0
                    except (ValueError, TypeError):
                        s = 1.0
                    if not (np.isfinite(m) and abs(m) < 1e15):
                        m = 0.0
                    if not (np.isfinite(s) and 1e-10 < abs(s) < 1e15):
                        s = 1.0
                    X[c] = (X[c] - m) / s
        # 标准化后 clip 到 [-5, 5]，避免极端 z-score 导致预测爆炸
        X = X.fillna(0).clip(-5.0, 5.0)
        return X[coef_cols] if coef_cols else X

    def predict(factor_df: pd.DataFrame) -> pd.Series:
        X_model = prepare(factor_df)
        pred = X_model.values @ coef + intercept
        return pd.Series(pred, index=factor_df.index)

    predict.prepare = prepare
    predict.coef = coef
    predict.intercept = intercept
    predict.coef_cols = coef_cols
    return predict, alpha_cols


def _compute_monthly_metrics(
    combined_df: pd.DataFrame,
    daily_strategy_return: pd.Series,
    cost_series: pd.Series,
) -> pd.DataFrame:
    """按月份统计策略指标，返回 DataFrame(month, 交易日数, 累计收益, 日均收益, 夏普, 最大回撤, 卡玛, 日胜率, 个股胜率, 盈亏比, 扣费后累计)"""
    if daily_strategy_return.empty or len(daily_strategy_return) < 2:
        return pd.DataFrame()
    dr = daily_strategy_return.copy()
    dr.index = pd.to_datetime(dr.index)
    cost = cost_series.reindex(dr.index, fill_value=0.0)
    months = dr.index.to_period('M').astype(str)
    rows = []
    for month in sorted(months.unique()):
        mask = months == month
        ret = dr[mask].copy()
        if len(ret) < 1:
            continue
        mean_raw = float(ret.mean())
        if abs(mean_raw) > 0.5:
            ret = ret / 100.0
        n_days = len(ret)
        total_ret = float(ret.sum())
        std_ret = float(ret.std()) if n_days > 1 else 1e-10
        sharpe = (float(ret.mean()) / std_ret * np.sqrt(252)) if std_ret > 0 else 0.0
        cum = ret.cumsum()
        peak = cum.cummax()
        dd = cum - peak
        max_dd = float((-dd).max()) if len(dd) else 0.0
        calmar = (total_ret / max_dd) if max_dd > 0 else (total_ret if total_ret <= 0 else np.inf)
        win_rate_daily = float((ret > 0).mean())
        cost_m = float(cost[mask].sum())
        total_net = float(total_ret - cost_m)
        valid_dates = set(ret.index)
        stock_ret = combined_df[combined_df['dt'].isin(valid_dates)]['future_return'].dropna()
        win_rate_stock = float((stock_ret > 0).mean()) if len(stock_ret) > 0 else np.nan
        wins = stock_ret[stock_ret > 0]
        losses = stock_ret[stock_ret < 0]
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        plr = (avg_win / abs(avg_loss)) if (avg_loss != 0 and len(losses) > 0) else (np.inf if len(wins) > 0 else np.nan)
        rows.append({
            'month': month,
            'n_days': n_days,
            'total_return': total_ret,
            'mean_daily': float(ret.mean()),
            'sharpe': sharpe,
            'max_dd': max_dd,
            'calmar': calmar,
            'win_rate_daily': win_rate_daily,
            'win_rate_stock': win_rate_stock,
            'profit_loss_ratio': plr,
            'total_return_net': total_net,
        })
    return pd.DataFrame(rows)


def _compute_metrics(combined_df: pd.DataFrame, top_k: int, exclude_last_day: bool = True, exclude_last_n: int = None) -> dict:
    """从 combined_df 计算策略指标。exclude_last_day=True 时排除最后一天；exclude_last_n 指定时排除最后 N 天（用于未来 N 日收益）"""
    if 'future_return' not in combined_df.columns or combined_df.empty:
        return {'total_return_net': 0.0, 'min_daily': 0.0, 'calmar': 0.0}
    daily_strategy_return = combined_df.groupby('dt')['future_return'].mean()
    if exclude_last_n is not None and exclude_last_n >= 1 and len(daily_strategy_return) > 1:
        sorted_dates = sorted(daily_strategy_return.index)
        to_drop = sorted_dates[-exclude_last_n:] if len(sorted_dates) >= exclude_last_n else [sorted_dates[-1]]
        daily_strategy_return = daily_strategy_return.drop(to_drop, errors='ignore')
    elif exclude_last_day and len(daily_strategy_return) > 1:
        last_date = daily_strategy_return.index.max()
        daily_strategy_return = daily_strategy_return.drop(last_date, errors='ignore')
    daily_strategy_return = daily_strategy_return.dropna()
    if len(daily_strategy_return) < 2:
        return {'total_return_net': 0.0, 'min_daily': 0.0, 'calmar': 0.0}
    mean_daily_raw = float(daily_strategy_return.mean())
    if abs(mean_daily_raw) > 0.5:
        daily_strategy_return = daily_strategy_return / 100.0
    commission_rate, transfer_fee_rate, stamp_tax_rate = 0.0003, 0.00001, 0.0005
    buy_cost_rate = commission_rate + transfer_fee_rate
    sell_cost_rate = commission_rate + transfer_fee_rate + stamp_tax_rate
    daily_stocks = {dt: set(combined_df[combined_df['dt'] == dt]['代码'].tolist()) for dt in sorted(combined_df['dt'].unique())}
    sorted_dates = sorted(daily_stocks.keys())
    daily_costs = []
    for i, dt in enumerate(sorted_dates):
        if i == 0:
            buy_ratio, sell_ratio = 1.0, 0.0
        else:
            prev_stocks = daily_stocks[sorted_dates[i - 1]]
            curr_stocks = daily_stocks[dt]
            sell_ratio = len(prev_stocks - curr_stocks) / top_k if top_k > 0 else 0.0
            buy_ratio = len(curr_stocks - prev_stocks) / top_k if top_k > 0 else 0.0
        daily_costs.append(sell_ratio * sell_cost_rate + buy_ratio * buy_cost_rate)
    cost_series = pd.Series(daily_costs, index=sorted_dates)
    cost_series = cost_series.reindex(daily_strategy_return.index, fill_value=0.0)
    daily_strategy_return_net = daily_strategy_return - cost_series
    total_return_net = float(daily_strategy_return_net.sum())
    min_daily = float(daily_strategy_return.min())
    cum_net = daily_strategy_return_net.cumsum()
    peak = cum_net.cummax()
    dd = cum_net - peak
    max_dd = float((-dd).max()) if len(dd) else 0.0
    calmar = (total_return_net / max_dd) if max_dd > 0 else (total_return_net if total_return_net <= 0 else float('inf'))
    return {'total_return_net': total_return_net, 'min_daily': min_daily, 'calmar': calmar}


# 多进程搜索 vol-lambda 的全局数据（由 initializer 注入）
_worker_search_data = None


def _init_search_worker(precomputed, top_k, ret_nd, future_days):
    """多进程 worker 初始化：预计算数据已包含 predicted_return，worker 只需按 λ 调整并评估"""
    global _worker_search_data
    _worker_search_data = {
        'precomputed': precomputed,
        'top_k': top_k,
        'ret_nd': ret_nd,
        'future_days': future_days,
    }


def _worker_search_vol_lambda(lam: float) -> dict:
    """多进程 worker：计算单个 λ 的指标。使用预计算的 predicted_return，避免重复调用 predict_fn。"""
    global _worker_search_data
    d = _worker_search_data
    precomputed = d['precomputed']  # [(day_df with predicted_return, vol_20d), ...]
    top_k = d['top_k']
    ret_nd = d['ret_nd']
    future_days = d['future_days']
    top_per_day_list = []
    for day_df in precomputed:
        day_df = day_df.copy()
        day_df['predicted_future_return'] = day_df['predicted_return'] - lam * day_df['vol_20d']
        day_df = day_df.sort_values('predicted_future_return', ascending=False).head(top_k)
        top_per_day_list.append(day_df)
    combined_df = pd.concat(top_per_day_list, ignore_index=True)
    if ret_nd is not None and not ret_nd.empty:
        combined_df = combined_df.drop(columns=['future_return'], errors='ignore')
        combined_df = combined_df.merge(ret_nd, on=['dt', '代码'], how='left')
        combined_df = combined_df.rename(columns={'future_return_nd': 'future_return'})
    exclude_last_n = future_days if future_days >= 1 else None
    metrics = _compute_metrics(combined_df, top_k, exclude_last_n=exclude_last_n)
    return {'vol_lambda': lam, 'total_return_net': metrics['total_return_net'], 'min_daily': metrics['min_daily'], 'calmar': metrics['calmar']}


def run_prediction_with_vol_lambda(
    factor_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    dates_to_use: list,
    predict_fn,
    vol_lambda: float,
    top_k: int,
    ret_nd: pd.DataFrame = None,
    future_days: int = 1,
    unbuyable_map: dict = None,
    sector_filter_config=None,
    sector_momentum_lookup: pd.DataFrame = None,
    base_dir: str = None,
    regime_df: pd.DataFrame = None,
    regime_predict_fn=None,
) -> tuple:
    """给定 vol_lambda 运行预测，返回 (combined_df, metrics_dict)。

    regime_df / regime_predict_fn 提供时启用 regime-aware 模式：
      - bear 状态跳过选股（空仓）
      - 其他状态用 regime_predict_fn 调整 coef 后预测
    ret_nd: 可选，未来 N 日收益率 (dt, 代码, future_return_nd)；提供时用于评估，替代 factor_df 的次日收益。
    future_days: 评估时排除最后 N 天（未来 N 日收益未出）。
    unbuyable_map: {dt: set(代码)} 信号日 T 当日涨跌停/停牌（来自 load_unbuyable_stocks，不含 T+1）。"""
    unbuyable_map = unbuyable_map or {}
    try:
        from sector_post_filter import SectorPostFilterConfig, apply_sector_momentum_filter
    except ImportError:
        from factor_gen.sector_post_filter import SectorPostFilterConfig, apply_sector_momentum_filter
    sector_cfg = (
        sector_filter_config
        if isinstance(sector_filter_config, SectorPostFilterConfig)
        else SectorPostFilterConfig.from_dict(sector_filter_config)
    )
    # regime 查表：dt_norm -> regime 字符串
    regime_lookup = {}
    if regime_df is not None and not regime_df.empty:
        regime_lookup = dict(zip(regime_df['dt'], regime_df['regime']))

    top_per_day_list = []
    n_regime_skipped = 0
    regime_used = {}
    # 执行顺序：① 剔除涨跌停/停牌 → ② Alpha 预测 → ③ 板块动量筛选 → ④ 选股 top_k
    for d in dates_to_use:
        day_df = factor_df[factor_df['dt'] == d].copy()
        if len(day_df) == 0:
            continue
        # ① 仅剔除信号日 T（如 3/1）涨跌停/停牌；不用 T+1（3/2）行情
        dt_norm = pd.Timestamp(d).normalize()
        exclude_codes = unbuyable_map.get(dt_norm, set())
        if exclude_codes:
            day_df_excl = day_df[~day_df['代码'].astype(str).isin(exclude_codes)]
            # 若排除后无剩余股票（可能是当日行情数据不全导致全部误判停牌），则不排除
            if len(day_df_excl) > 0:
                day_df = day_df_excl
        if len(day_df) == 0:
            continue

        # Regime-aware: bear 状态跳过（空仓）
        regime = regime_lookup.get(dt_norm)
        if regime_predict_fn is not None and regime is not None:
            if regime == 'bear':
                n_regime_skipped += 1
                continue
            combined_alpha = regime_predict_fn(day_df, regime).values
            regime_used[dt_norm] = regime
        elif 'predicted_return' in day_df.columns and day_df['predicted_return'].notna().any():
            combined_alpha = day_df['predicted_return'].values
        else:
            combined_alpha = predict_fn(day_df).values
        day_df['predicted_future_return'] = combined_alpha
        day_vol = vol_df[vol_df['dt'] == d][['代码', 'vol_20d']]
        day_df = day_df.merge(day_vol, on='代码', how='left')
        day_df['vol_20d'] = day_df['vol_20d'].fillna(0.0)
        day_df['predicted_future_return'] = day_df['predicted_future_return'] - vol_lambda * day_df['vol_20d']
        day_df = day_df.drop(columns=['vol_20d'])
        if sector_cfg.enabled and sector_momentum_lookup is not None:
            day_df, _top_sectors = apply_sector_momentum_filter(
                day_df,
                d,
                sector_momentum_lookup,
                sector_cfg,
                base_dir=base_dir,
            )
        # ④ 选股：按预测收益排序取 top_k
        day_df = day_df.sort_values('predicted_future_return', ascending=False).head(top_k)
        top_per_day_list.append(day_df)
    if regime_predict_fn is not None and n_regime_skipped > 0:
        print(f"  [regime-aware] bear 状态空仓跳过 {n_regime_skipped} 天")
    if not top_per_day_list:
        return None, {'total_return_net': 0.0, 'min_daily': 0.0, 'calmar': 0.0}
    combined_df = pd.concat(top_per_day_list, ignore_index=True)
    # ③ 计算第二日收益：对选中的股票 merge future_return
    if ret_nd is not None and not ret_nd.empty:
        combined_df = combined_df.drop(columns=['future_return'], errors='ignore')
        combined_df = combined_df.merge(ret_nd, on=['dt', '代码'], how='left')
        combined_df = combined_df.rename(columns={'future_return_nd': 'future_return'})
    exclude_last_n = future_days if future_days >= 1 else None
    metrics = _compute_metrics(combined_df, top_k, exclude_last_n=exclude_last_n)
    return combined_df, metrics


def main():
    parser = argparse.ArgumentParser(
        description='因子预测：加载 factor_cache 中的因子与权重，预测第二天收益率'
    )
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'缓存目录，默认 <项目根>/{FACTOR_CACHE_DIR}')
    parser.add_argument('--out', type=str, default=None,
                        help='预测结果输出路径（CSV），保存到 data/ 下；默认按 universe/model/rolling 自动命名，'
                             '如 predict_csi300_linear.csv（滚动）/ predict_csi300_linear_fixed.csv（固定权重）')
    parser.add_argument('--data-csv', type=str, default=None,
                        help='行情 CSV 路径（用于读取股票简称）')
    parser.add_argument('--last-days', type=int, default=1,
                        help='预测最后几个交易日（默认 1）')
    parser.add_argument('--last-months', type=float, default=None,
                        help='取最近 N 个月内的交易日，覆盖 --last-days')
    parser.add_argument('--start-date', type=str, default=None,
                        help='固定起始日期，如 2026-01-06；可单独或与 --end-date 使用')
    parser.add_argument('--end-date', type=str, default=None,
                        help='固定结束日期，如 2026-02-09；可单独或与 --start-date 使用')
    parser.add_argument('--top', type=int, default=5,
                        help='每天取前几只股票（默认 5）')
    parser.add_argument('--future-days', type=int, default=1,
                        help='计算未来 N 日收益率用于评估（默认 1=次日）；>1 时从行情 CSV 计算 N 日持有收益')
    parser.add_argument('--vol-window', type=int, default=20,
                        help='收益率滚动标准差窗口（日），default 20')
    parser.add_argument('--vol-lambda', type=float, default=0.0,
                        help='波动率惩罚系数 λ：predicted_return = alpha - λ*vol_20d，default 0')
    parser.add_argument('--search-vol-lambda', action='store_true',
                        help='搜索最优 λ：在 0,0.01,...,1.0 中找扣除手续费后累计收益最高、单日最大跌幅最低的参数')
    parser.add_argument('--search-workers', type=int, default=24,
                        help='vol-lambda 搜索并行进程数（默认 24）')
    parser.add_argument(
        '--sector-filter-window',
        type=int,
        default=None,
        help='预测后板块动量窗口（交易日数，任意正整数），默认读 linear_weights.json 或 5',
    )
    parser.add_argument(
        '--sector-filter-top-n',
        type=int,
        default=None,
        help='保留动量最高的 N 个板块，默认读 linear_weights.json 或 10',
    )
    parser.add_argument(
        '--sector-filter',
        action='store_true',
        help='启用预测后板块动量筛选（默认关闭；也可读 linear_weights.json 中 sector_post_filter.enabled）',
    )
    parser.add_argument(
        '--no-sector-filter',
        action='store_true',
        help='显式禁用预测后板块动量筛选',
    )
    parser.add_argument(
        '--regime-aware',
        action='store_true',
        help='启用市场状态自适应因子加权（需先运行 regime_detector.py 生成 market_regime_daily.csv）',
    )
    parser.add_argument(
        '--no-coef',
        action='store_true',
        help='不使用线性回归 coef，改用类别聚合方案（regime 直接控制类别权重，类别内因子等权）。需配合 --regime-aware',
    )
    parser.add_argument(
        '--gate',
        action='store_true',
        help='启用市场引导门控（方案B）：用学习到的门控网络根据市场状态向量动态调整类别权重。需先运行 gate_train.py 生成 gate_weights.json 和 build_market_state_vector.py 生成 market_state_vector.csv',
    )
    parser.add_argument('--universe', default=None,
                        help='universe: csi800|csi300|csi500（默认 csi800，读 ALPHA_UNIVERSE）。'
                             '决定默认 cache_dir/data_csv/out/index 路径。')
    parser.add_argument('--rolling', dest='rolling', action='store_true', default=None,
                        help='使用滚动训练权重。linear 读 rolling_weights.json，--model xgb 读 rolling_weights_xgb.json。'
                             '默认：对应文件存在时自动启用。')
    parser.add_argument('--no-rolling', dest='rolling', action='store_false',
                        help='禁用滚动训练，退回固定线性权重 linear_weights.json')
    parser.add_argument('--model', default='linear', choices=['linear', 'xgb'],
                        help='滚动模型：linear=rolling_weights.json（默认）；xgb=rolling_weights_xgb.json')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    universe = _resolve_universe(args)
    # 显式同步到环境变量，确保下游 industry_neutralize._active_universe() 等读取到
    # 与 --universe 一致的值（否则会回退到默认 csi800，加载错误的行业 panel）。
    os.environ["ALPHA_UNIVERSE"] = universe
    fp = universe_factor_paths(universe) if universe_factor_paths else None
    cache_dir = args.cache_dir or (fp["cache_dir"] if fp else os.path.join(base_dir, FACTOR_CACHE_DIR))
    data_csv = args.data_csv or stock_data_path(base_dir, universe=universe)
    default_out = fp["predict_out"] if fp else None

    print("=" * 60)
    model_kind = args.model
    title = "XGBoost 滚动权重" if model_kind == "xgb" else "线性回归权重"
    print(f"因子预测（{title}）  universe={universe}")
    print("=" * 60)
    print(f"  cache_dir: {cache_dir}")
    print(f"  data_csv: {data_csv}")

    # 1. 加载因子值
    print("\n[1/4] 加载因子值...")
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    print(f"  因子值: {factor_df.shape[0]} 行")

    unique_dates = sorted(factor_df['dt'].dropna().unique())
    if args.start_date is not None or args.end_date is not None:
        start_ts = pd.Timestamp(args.start_date) if args.start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(unique_dates[-1])
        dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        if not dates_to_use:
            dates_to_use = unique_dates[-1:]
        time_desc = f"固定区间 {start_ts.date()} ~ {end_ts.date()} 共{len(dates_to_use)}个交易日"
    elif args.last_months is not None:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=args.last_months)
        dates_to_use = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
        if not dates_to_use:
            dates_to_use = unique_dates[-1:]
        time_desc = f"最近{args.last_months}个月共{len(dates_to_use)}个交易日"
    else:
        last_n = max(1, args.last_days)
        dates_to_use = unique_dates[-last_n:] if len(unique_dates) >= last_n else unique_dates
        time_desc = f"最后{len(dates_to_use)}天"
    # 非固定区间时，确保包含最后一天（即使次日收益未出，也输出预测结果）
    if args.start_date is None and args.end_date is None and unique_dates and (not dates_to_use or dates_to_use[-1] != unique_dates[-1]):
        dates_to_use = sorted(set(dates_to_use) | {unique_dates[-1]})
    print(f"  取 {time_desc}")
    if dates_to_use:
        start_dt = pd.Timestamp(dates_to_use[0]).strftime('%Y-%m-%d')
        end_dt = pd.Timestamp(dates_to_use[-1]).strftime('%Y-%m-%d')
        print(f"  预测数据区间: {start_dt} 至 {end_dt}")

    # 2. 加载线性权重，构建预测函数
    print("\n[2/4] 加载模型权重...")
    scaling_params = load_scaling_params(cache_dir)
    # 滚动训练优先：对应 model 的权重文件存在且未显式禁用则启用
    rolling_weights = load_rolling_weights(cache_dir, model=model_kind)
    use_rolling = args.rolling if args.rolling is not None else (rolling_weights is not None)
    if use_rolling and rolling_weights is None:
        miss = "rolling_weights_xgb.json" if model_kind == "xgb" else "rolling_weights.json"
        hint = "python3 factor_gen/rolling_train.py --model xgb" if model_kind == "xgb" else "python3 factor_gen/rolling_train.py"
        print(f"  ⚠️ 未找到 {miss}，回退固定线性权重；可运行 {hint} 生成")
        use_rolling = False
        model_kind = "linear"
    if use_rolling and (args.gate or args.regime_aware):
        print(f"  [rolling] 滚动训练模式不使用 gate/regime 门控（已按要求移除），--gate/--regime-aware 被忽略")

    # 输出文件按 滚动/固定权重（及模型类型）区分，避免互相覆盖：
    #   滚动:   predict_csi300_linear.csv / predict_csi300_xgb.csv（csi800 滚动保持 predict_linear.csv）
    #   固定:   predict_csi300_linear_fixed.csv / predict_csi300_xgb_fixed.csv
    # 显式传 --out 时完全按用户指定，不做改写。
    if not args.out:
        if default_out:
            stem, ext = os.path.splitext(os.path.basename(default_out))
        else:
            stem, ext = f"predict_{universe}", ".csv"
        # jq_common 的默认名固定为 _linear；按实际模型替换/追加模型名
        if model_kind == "xgb":
            stem = stem[:-len("_linear")] + "_xgb" if stem.endswith("_linear") else stem + "_xgb"
        if not use_rolling:
            stem += "_fixed"
        args.out = f"{stem}{ext}"
        print(f"  输出文件: data/predict/{args.out}（{'滚动' if use_rolling else '固定'}权重, model={model_kind}）")

    scale_per_stock = None
    name_map = load_alpha_names(cache_dir)
    if use_rolling:
        n_coh = len(rolling_weights.get('cohorts', []))
        first = rolling_weights['cohorts'][0]['cohort_date']
        last = rolling_weights['cohorts'][-1]['cohort_date']
        tws = [c.get("train_win") for c in rolling_weights.get("cohorts", []) if c.get("train_win")]
        tw_top = rolling_weights.get("train_win")
        tw_set = sorted(set(tws)) if tws else ([tw_top] if tw_top else [])
        mc = rolling_weights.get("max_corr")
        tw_msg = ",".join(str(x) for x in tw_set) if tw_set else "未知(旧文件未记录)"
        extra = f"model={model_kind}, train_win={tw_msg}日"
        if mc is not None:
            extra += f", max_corr={mc}"
        if len(tw_set) > 1:
            extra += "  ⚠️ 各 cohort 训练窗口不一致，多半是 --all 未覆盖旧权重"
        print(f"  滚动训练模式: {n_coh} 个 cohort ({first} ~ {last})，逐日选最近 cohort 预测")
        print(f"  {extra}")
        last_c = rolling_weights['cohorts'][-1]
        model_n = len(last_c.get('model_feature_columns') or [])
        if model_kind == "xgb" or last_c.get("model_type") == "xgb":
            predict_fn, alpha_cols = build_rolling_xgb_predictor(
                rolling_weights, scaling_params, cache_dir, name_map)
            print(f"  最新 cohort XGB, 入选因子: {model_n} 个, file={last_c.get('model_file')}")
            linear_params = {'intercept': 0.0,
                             'coef': [0.0] * model_n,
                             'scale_mode': 'daily_cross_section',
                             'model_feature_columns': last_c.get('model_feature_columns') or [],
                             'sector_post_filter': {},
                             'model_type': 'xgb'}
        else:
            predict_fn, alpha_cols = build_rolling_predictor(rolling_weights, scaling_params, name_map)
            print(f"  最新 cohort 截距: {last_c['intercept']:.6f}, 入选因子: {model_n} 个")
            linear_params = {'intercept': last_c['intercept'],
                             'coef': last_c['coef'],
                             'scale_mode': 'daily_cross_section',
                             'model_feature_columns': last_c.get('model_feature_columns') or [],
                             'sector_post_filter': {}}
    else:
        linear_params = load_linear_weights(cache_dir)
        if linear_params.get('scale_mode') == 'per_stock':
            try:
                scale_per_stock = load_scaling_params_per_stock(cache_dir)
                print(f"  已加载按股票标准化参数: {len(scale_per_stock)} 只股票")
            except FileNotFoundError as e:
                print(f"  警告: {e}，将使用全局标准化")
        elif linear_params.get('scale_mode') == 'daily_cross_section':
            gs = linear_params.get('global_scale_columns') or {}
            rs = linear_params.get('rolling_scale_columns') or []
            parts = []
            if gs:
                parts.append(f"市场指数全样本 {len(gs)} 列")
            if rs:
                w = linear_params.get('rolling_scale_window', 20)
                parts.append(f"市场 regime/板块宽表 rolling{w} {len(rs)} 列")
            parts.append("其余按日横截面")
            print(f"  标准化模式: {' + '.join(parts)}")
        predict_fn, alpha_cols = build_linear_predictor(
            scaling_params, linear_params, scale_per_stock,
            rolling_history_df=factor_df, name_map=name_map,
        )
        model_n = len(linear_params.get('model_feature_columns') or linear_params.get('coef', []))
        print(f"  截距: {linear_params['intercept']:.6f}, 模型系数: {model_n} 个")

    # 市场引导门控（方案B）：加载 gate_weights.json + market_state_vector.csv，包装 predict_fn
    if args.gate and not use_rolling:
        gate_path = os.path.join(cache_dir, 'gate_weights.json')
        msv_path = os.path.join(cache_dir, 'market_state_vector.csv')
        if not os.path.exists(gate_path) or not os.path.exists(msv_path):
            print(f"  ⚠️ 未找到 {gate_path} 或 {msv_path}，请先运行 build_market_state_vector.py 和 gate_train.py；将退回普通线性模式")
            args.gate = False
        else:
            import json as _json
            with open(gate_path, 'r', encoding='utf-8') as _f:
                gate_weights = _json.load(_f)
            msv_df = pd.read_csv(msv_path)
            predict_fn = build_gate_predictor(predict_fn, gate_weights, msv_df)
            print(f"  [gate] 市场引导门控已启用（温和+coef主导）：{len(gate_weights['features'])} 维市场状态 → {len(gate_weights['categories'])} 类别权重（gate=1+0.5*tanh, 范围[0.5,1.5], 乘到 coef 上）")
            # 打印几个日期的 gate 分布供参考
            _gate_lookup = predict_fn.gate_lookup
            _cats = gate_weights['categories']
            _cat_idx = np.array(gate_weights['cat_idx'])
            _sample_dts = sorted(_gate_lookup.keys())
            if _sample_dts:
                _d0 = _sample_dts[len(_sample_dts)//2]
                _gpf = _gate_lookup[_d0]  # 135 维（按类别展开后的门控权重）
                # 还原各类别权重（取每个类别第一个因子的 gpf）
                _cat_w = {}
                for ci, cn in enumerate(_cats):
                    mask = _cat_idx == ci
                    if mask.any():
                        _cat_w[cn] = float(_gpf[mask][0])
                print(f"  [gate] 示例 {_d0.date()} 类别权重: " + ", ".join(f"{k}={v:.3f}" for k, v in _cat_w.items()))
    try:
        from sector_post_filter import (
            SectorPostFilterConfig,
            build_sector_momentum_lookup,
        )
    except ImportError:
        from factor_gen.sector_post_filter import (
            SectorPostFilterConfig,
            build_sector_momentum_lookup,
        )
    saved_sf = linear_params.get('sector_post_filter') or {}
    if args.no_sector_filter:
        sf_enabled = False
    elif args.sector_filter:
        sf_enabled = True
    elif args.sector_filter_window is not None or args.sector_filter_top_n is not None:
        sf_enabled = True
    else:
        sf_enabled = bool(saved_sf.get('enabled', False))
    sector_cfg = SectorPostFilterConfig(
        window=args.sector_filter_window if args.sector_filter_window is not None else int(saved_sf.get('window', 5)),
        top_n=args.sector_filter_top_n if args.sector_filter_top_n is not None else int(saved_sf.get('top_n', 10)),
        enabled=sf_enabled,
    )
    sector_mom_lookup = None
    if sector_cfg.enabled:
        sector_mom_lookup = build_sector_momentum_lookup(
            factor_df, name_map, sector_cfg.window, base_dir=base_dir,
        )
        print(
            f"  板块后筛选: 近 {sector_cfg.window} 日动量 top {sector_cfg.top_n} 板块内选股"
        )
    elif saved_sf:
        print("  板块后筛选: 未启用（sector_post_filter.enabled=false）")
    vol_window = args.vol_window
    print(f"  预测时: alpha - λ*vol_{vol_window}d，λ={args.vol_lambda}")
    print(f"  评估收益: 未来 {args.future_days} 日收益率")

    # Regime-aware 加载（滚动训练模式不使用 regime 门控）
    regime_df = None
    regime_predict_fn = None
    if args.regime_aware and not use_rolling:
        regime_df = load_regime_data(cache_dir)
        if regime_df is None:
            print("  ⚠️ 未找到 market_regime_daily.csv，请先运行 regime_detector.py；将退回普通模式")
            args.regime_aware = False
        else:
            category_map = load_category_map(cache_dir)
            if not category_map:
                print("  ⚠️ 未找到 factor_category_map.csv，请先运行 build_factor_category_map.py；将退回普通模式")
                args.regime_aware = False
            else:
                if args.no_coef:
                    regime_predict_fn = build_category_aggregate_predictor(predict_fn, name_map, category_map)
                    print(f"  [regime-aware] 模式: 类别聚合（不使用 coef），regime 直接控制类别权重")
                    print(f"  [regime-aware] 类别权重: bull→动量0.35/均值回归0.15; sideways→动量0.15/均值回归0.35")
                else:
                    regime_predict_fn = build_regime_aware_predictor(predict_fn, name_map, category_map)
                    print(f"  [regime-aware] 模式: coef×regime乘数（保留线性回归权重，叠加 regime 调节）")
                    print(f"  [regime-aware] 因子权重乘数: bull→动量×1.2/均值回归×0.5; sideways→动量×0.6/均值回归×1.3")
                # 统计预测区间内各 regime 天数
                dates_ts = [pd.Timestamp(d).normalize() for d in dates_to_use]
                in_regime = regime_df[regime_df['dt'].isin(dates_ts)]
                if not in_regime.empty:
                    counts = in_regime['regime'].value_counts()
                    print(f"  [regime-aware] 预测区间 regime 分布: {dict(counts)}")
                    n_bear = int(counts.get('bear', 0))
                    if n_bear > 0:
                        print(f"  [regime-aware] bear 状态将空仓 {n_bear} 天")

    # 2.5 计算每只股票 20 日收益率标准差（用于 predicted_return - λ*vol）
    vol_df = None
    if 'future_return' in factor_df.columns:
        vol_df = factor_df[['dt', '代码', 'future_return']].copy()
        vol_df = vol_df.sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(vol_window, min_periods=2).std()
        )
    else:
        vol_df = factor_df[['dt', '代码']].copy()
        vol_df['vol_20d'] = 0.0

    # 信号日 T 涨跌停/停牌（不含 T+1）
    if FILTER_UNBUYABLE:
        unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use)
        if unbuyable_map:
            n_excl = sum(len(s) for s in unbuyable_map.values())
            print(f"  已加载信号日涨跌停/停牌过滤: {len(unbuyable_map)} 天共 {n_excl} 条")
    else:
        unbuyable_map = {}

    if args.search_vol_lambda:
        ret_nd = None
        if args.future_days > 1:
            print(f"  计算未来 {args.future_days} 日收益率（从 {data_csv}）用于搜索...")
            try:
                ret_nd = compute_future_return_nd(data_csv, args.future_days)
            except Exception as e:
                print(f"  警告: 加载 N 日收益率失败 {e}，将使用 factor_cache 的次日收益")
        # 预计算：predict_fn 只跑一次，避免 101 次重复
        print(f"\n[3/4] 预计算预测值（仅执行一次，约 {len(dates_to_use)} 天）...")
        precomputed = []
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
            cols = ['dt', '代码', 'predicted_return', 'vol_20d']
            if 'future_return' in day_df.columns:
                cols.append('future_return')
            precomputed.append(day_df[cols].copy())
        lambdas = [round(i / 100, 2) for i in range(101)]
        n_workers = max(1, args.search_workers)
        print(f"  搜索 vol-lambda（{lambdas[0]}~{lambdas[-1]}，{n_workers} 进程并行）...")
        init_args = (precomputed, args.top, ret_nd, args.future_days)
        if n_workers <= 1:
            _init_search_worker(*init_args)
            results = [_worker_search_vol_lambda(lam) for lam in lambdas]
        else:
            with Pool(processes=n_workers, initializer=_init_search_worker, initargs=init_args) as pool:
                results = pool.map(_worker_search_vol_lambda, lambdas)
        df_res = pd.DataFrame(results)
        df_res['score'] = df_res['total_return_net'] + 0.5 * df_res['min_daily']
        best_idx = df_res['score'].idxmax()
        best_lam = df_res.loc[best_idx, 'vol_lambda']
        print("\n" + "=" * 70)
        print("vol-lambda 搜索结果")
        print("=" * 70)
        for _, r in df_res.iterrows():
            mark = " ★ 推荐" if r['vol_lambda'] == best_lam else ""
            calmar_str = f"{r['calmar']:.4f}" if np.isfinite(r['calmar']) else "N/A"
            print(f"  λ={r['vol_lambda']:.2f}: 扣除手续费累计收益 {r['total_return_net']:.4%}, "
                  f"单日组合最大跌幅 {r['min_daily']:.4%}, 卡玛比率 {calmar_str}{mark}")
        print("=" * 70)
        print(f"推荐 vol-lambda = {best_lam:.2f} （综合评分最高：累计收益 + 0.5×单日最大跌幅）")
        print(f"  使用: --vol-lambda {best_lam:.2f}")
        return None

    # 3. 预测：alpha - λ*vol_20d，按 predicted_future_return 排序选股
    print("\n[3/4] 计算预测值并选股...")
    print("  执行顺序：① 剔除信号日 T 涨跌停/停牌 → ② 选股(top_k) → ③ 算 T+1 收益（持仓可在 T+1 涨停）")
    ret_nd = None
    if args.future_days > 1:
        print(f"  计算未来 {args.future_days} 日收益率（从 {data_csv}）...")
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
        except Exception as e:
            print(f"  警告: 加载 N 日收益率失败 {e}，将使用 factor_cache 的次日收益")
    combined_df, _ = run_prediction_with_vol_lambda(
        factor_df, vol_df, dates_to_use, predict_fn, args.vol_lambda, args.top,
        ret_nd=ret_nd, future_days=args.future_days, unbuyable_map=unbuyable_map,
        sector_filter_config=sector_cfg,
        sector_momentum_lookup=sector_mom_lookup,
        base_dir=base_dir,
        regime_df=regime_df,
        regime_predict_fn=regime_predict_fn,
    )

    if combined_df is None:
        print("  无有效预测数据")
        return None
    top_k = args.top

    # 4. 统计
    print(f"\n[4/4] 结果（{time_desc}，每天前 {top_k} 只）")
    print("=" * 60)
    valid = combined_df['predicted_future_return'].notna()
    print(f"总行数: {len(combined_df)}")
    ret_label = f"未来{args.future_days}日" if args.future_days > 1 else "第二天"
    print(f"预测{ret_label}收益率 - 均值: {combined_df.loc[valid, 'predicted_future_return'].mean():.6f}")
    if 'future_return' in combined_df.columns:
        both = combined_df[['predicted_future_return', 'future_return']].dropna(how='any')
        if len(both) >= 2:
            corr = both['predicted_future_return'].corr(both['future_return'])
            print(f"预测值与真实{ret_label}收益率相关系数: {corr:.6f}")

    # 策略收益、夏普、最大回撤、手续费、卡玛（排除最后一天，因其次日收益未出）
    if 'future_return' in combined_df.columns:
        daily_strategy_return = combined_df.groupby('dt')['future_return'].mean()
        if len(daily_strategy_return) > 1 and args.future_days >= 1:
            # 排除最后 future_days 天（未来 N 日收益未出）
            sorted_dates = sorted(daily_strategy_return.index)
            to_drop = sorted_dates[-args.future_days:] if len(sorted_dates) >= args.future_days else [sorted_dates[-1]]
            daily_strategy_return = daily_strategy_return.drop(to_drop, errors='ignore')
        daily_strategy_return = daily_strategy_return.dropna()
        if len(daily_strategy_return) >= 2:
            exclude_n = args.future_days
            print(f"  统计效果时已排除最后{exclude_n}天（未来{args.future_days}日收益未出）")
            mean_daily_raw = float(daily_strategy_return.mean())
            if abs(mean_daily_raw) > 0.5:
                daily_strategy_return = daily_strategy_return / 100.0
            mean_daily = float(daily_strategy_return.mean())
            std_daily = float(daily_strategy_return.std())
            if std_daily <= 0:
                std_daily = 1e-10
            n_days = len(daily_strategy_return)
            total_return = float(daily_strategy_return.sum())
            sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0
            cum = daily_strategy_return.cumsum()
            peak = cum.cummax()
            dd = cum - peak
            max_dd = float((-dd).max()) if len(dd) else 0.0
            trough_date = dd.idxmin() if len(dd) and max_dd > 0 else None
            peak_date = None
            if trough_date is not None:
                before = cum.loc[:trough_date]
                if len(before) > 0:
                    pv = before.max()
                    peak_date = before[before == pv].index[-1]
            calmar = (total_return / max_dd) if max_dd > 0 else (total_return if total_return <= 0 else np.inf)
            win_rate_daily = float((daily_strategy_return > 0).mean())
            valid_dates = set(daily_strategy_return.index)
            stock_returns = combined_df[combined_df['dt'].isin(valid_dates)]['future_return'].dropna()
            win_rate_stock = float((stock_returns > 0).mean()) if len(stock_returns) > 0 else np.nan
            # 盈亏比 = 平均盈利 / |平均亏损|（在选股个股收益上计算）
            wins = stock_returns[stock_returns > 0]
            losses = stock_returns[stock_returns < 0]
            avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
            avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
            profit_loss_ratio = (avg_win / abs(avg_loss)) if (avg_loss != 0 and len(losses) > 0) else (np.inf if len(wins) > 0 else np.nan)
            print(f"策略日收益（{top_k} 只等权，未扣手续费）: {n_days} 个交易日, 日均 {mean_daily:.4%}, 日收益标准差 {std_daily:.4%}")
            stock_wr_str = f"{win_rate_stock:.2%}" if np.isfinite(win_rate_stock) else "N/A"
            print(f"每天{top_k}只选股胜率: 日胜率 {win_rate_daily:.2%}（{int((daily_strategy_return > 0).sum())}/{n_days} 天为正）, 个股胜率 {stock_wr_str}")
            plr_str = "∞" if (np.isinf(profit_loss_ratio) and profit_loss_ratio > 0) else (f"{profit_loss_ratio:.2f}" if np.isfinite(profit_loss_ratio) else "N/A")
            loss_detail = f"盈利股均 {avg_win:.4%} / 亏损股均 {abs(avg_loss):.4%}" if len(losses) > 0 else f"盈利股均 {avg_win:.4%}，无亏损"
            print(f"盈亏比: {plr_str} （{loss_detail}）")
            print(f"期间累计收益（未扣手续费）: {total_return:.4%}")
            print(f"夏普比率 (Sharpe, rf=0): {sharpe:.4f}")
            if trough_date is not None:
                print(f"最大回撤: {max_dd:.4%}  （{pd.Timestamp(peak_date).date() if peak_date else '?'} 峰值 → {pd.Timestamp(trough_date).date()} 谷底）")
            else:
                print(f"最大回撤: {max_dd:.4%}")
            min_daily = float(daily_strategy_return.min())
            min_daily_date = daily_strategy_return.idxmin()
            print(f"单日组合最大跌幅: {min_daily:.4%}  （{pd.Timestamp(min_daily_date).date()}）")
            print(f"卡玛比率 (Calmar): {calmar:.4f}")

            # 手续费（与 _compute_metrics 保持一致，确保搜索与预测结果一致）
            commission_rate, transfer_fee_rate, stamp_tax_rate = 0.0003, 0.00001, 0.0005
            buy_cost_rate = commission_rate + transfer_fee_rate
            sell_cost_rate = commission_rate + transfer_fee_rate + stamp_tax_rate
            daily_stocks = {dt: set(combined_df[combined_df['dt'] == dt]['代码'].tolist()) for dt in sorted(combined_df['dt'].unique())}
            sorted_dates = sorted(daily_stocks.keys())
            daily_costs = []
            for i, dt in enumerate(sorted_dates):
                if i == 0:
                    buy_ratio, sell_ratio = 1.0, 0.0
                else:
                    prev_stocks = daily_stocks[sorted_dates[i - 1]]
                    curr_stocks = daily_stocks[dt]
                    sell_ratio = len(prev_stocks - curr_stocks) / top_k if top_k > 0 else 0.0
                    buy_ratio = len(curr_stocks - prev_stocks) / top_k if top_k > 0 else 0.0
                daily_costs.append(sell_ratio * sell_cost_rate + buy_ratio * buy_cost_rate)
            cost_series = pd.Series(daily_costs, index=sorted_dates)
            cost_series = cost_series.reindex(daily_strategy_return.index, fill_value=0.0)
            total_cost = float(cost_series.sum())
            print(f"\n交易手续费: 期间累计 {total_cost:.4%}")
            daily_strategy_return_net = daily_strategy_return - cost_series
            total_return_net = float(daily_strategy_return_net.sum())
            max_dd_net = float((-(daily_strategy_return_net.cumsum() - daily_strategy_return_net.cumsum().cummax())).max()) if len(daily_strategy_return_net) else 0.0
            calmar_net = (total_return_net / max_dd_net) if max_dd_net > 0 else (total_return_net if total_return_net <= 0 else np.inf)
            print(f"扣除手续费后: 累计收益 {total_return_net:.4%}, 最大回撤 {max_dd_net:.4%}, 卡玛 {calmar_net:.4f}")

            # 分月统计
            monthly_df = _compute_monthly_metrics(combined_df, daily_strategy_return, cost_series)
            if not monthly_df.empty:
                print("\n" + "=" * 60)
                print("分月评测指标")
                print("=" * 60)
                for _, row in monthly_df.iterrows():
                    plr_str = "∞" if (np.isinf(row['profit_loss_ratio']) and row['profit_loss_ratio'] > 0) else (f"{row['profit_loss_ratio']:.2f}" if np.isfinite(row['profit_loss_ratio']) else "N/A")
                    wr_stock = f"{row['win_rate_stock']:.2%}" if np.isfinite(row['win_rate_stock']) else "N/A"
                    calmar_s = f"{row['calmar']:.4f}" if np.isfinite(row['calmar']) else "N/A"
                    print(f"\n  {row['month']}: {int(row['n_days'])} 个交易日")
                    print(f"    累计收益: {row['total_return']:.4%}, 日均: {row['mean_daily']:.4%}, 夏普: {row['sharpe']:.4f}, 最大回撤: {row['max_dd']:.4%}, 卡玛: {calmar_s}")
                    print(f"    日胜率: {row['win_rate_daily']:.2%}, 个股胜率: {wr_stock}, 盈亏比: {plr_str}")
                    print(f"    扣费后累计: {row['total_return_net']:.4%}")

    # 输出 CSV
    if args.out:
        base_cols = ['dt', '代码', 'predicted_future_return']
        alpha_cols_out = sorted([c for c in combined_df.columns if c.startswith('alpha_') and c[6:].isdigit()],
                                key=lambda x: int(x.split('_')[1]))
        out_df = combined_df[base_cols + alpha_cols_out].copy() if alpha_cols_out else combined_df[base_cols].copy()
        # alpha 列名改为原始名称（如 alpha192）
        alpha_names = load_alpha_names(cache_dir)
        alpha_cols_renamed = [alpha_names.get(c, c) for c in alpha_cols_out]
        if alpha_cols_out and alpha_names:
            out_df = out_df.rename(columns=dict(zip(alpha_cols_out, alpha_cols_renamed)))
        ret_col = f'未来{args.future_days}日真实收益率' if args.future_days > 1 else '第二天真实收益率'
        if 'future_return' in combined_df.columns:
            out_df[ret_col] = combined_df['future_return'].values
        else:
            out_df[ret_col] = np.nan
        index_excel = index_data_path(base_dir, universe=universe)
        if os.path.exists(index_excel):
            try:
                index_pct = load_index_pct(index_excel)
                out_df['指数涨跌幅'] = pd.to_datetime(out_df['dt']).map(index_pct)
            except Exception:
                out_df['指数涨跌幅'] = np.nan
        else:
            out_df['指数涨跌幅'] = np.nan
        if os.path.exists(data_csv):
            try:
                name_df = pd.read_csv(data_csv, encoding='utf-8-sig', usecols=['代码', '简称'])
                name_df = name_df.drop_duplicates(subset=['代码'], keep='first')
                out_df = out_df.merge(name_df, on='代码', how='left')
                out_df = out_df.rename(columns={'简称': '股票名称'})
            except Exception:
                out_df['股票名称'] = ''
        else:
            out_df['股票名称'] = ''
        out_df['代码'] = out_df['代码'].astype(str)
        beta_df = load_index_residualize_betas(cache_dir)
        if beta_df is not None:
            out_df = out_df.merge(beta_df, on='代码', how='left')
        else:
            out_df['b1'] = np.nan
            if 'b0' not in out_df.columns:
                out_df['b0'] = np.nan
        # 合并行业类型、总市值（从 jq panel data_csv 读取）
        out_df['dt'] = pd.to_datetime(out_df['dt'])
        out_df['总市值(万元)'] = np.nan
        try:
            industry_series = get_industry_for_df(out_df[['dt', '代码']].copy(), base_dir, verbose=True)
            out_df['行业类型'] = industry_series
        except Exception:
            out_df['行业类型'] = '未知'
        # 总市值从 data_csv (jq panel) 读取
        if os.path.exists(data_csv):
            try:
                mcap_df = pd.read_csv(data_csv, encoding='utf-8-sig', usecols=['dt', '代码', '总市值(万元)'])
                mcap_df['dt'] = pd.to_datetime(mcap_df['dt'])
                mcap_df = mcap_df.drop_duplicates(subset=['dt', '代码'], keep='first')
                mcap_merged = out_df[['dt', '代码']].merge(mcap_df, on=['dt', '代码'], how='left')
                out_df['总市值(万元)'] = mcap_merged['总市值(万元)']
            except Exception:
                pass
        # 列顺序：含指数残差化 b0/b1（来自 index_residualize_betas.csv）
        col_order = [
            'dt', '代码', '股票名称', 'b0', 'b1', '行业类型', '总市值(万元)',
            'predicted_future_return', ret_col,
        ] + alpha_cols_renamed + ['指数涨跌幅']
        out_df = out_df[[c for c in col_order if c in out_df.columns]]
        # 始终添加 regime 列（只要 regime 数据存在，无论是否启用 --regime-aware）
        regime_display_df = regime_df if (args.regime_aware and regime_df is not None) else load_regime_data(cache_dir)
        if regime_display_df is not None:
            regime_map = dict(zip(regime_display_df['dt'], regime_display_df['regime']))
            out_df['regime'] = pd.to_datetime(out_df['dt']).dt.normalize().map(regime_map)
            out_df['regime'] = out_df['regime'].fillna('N/A')
            # 把 regime 列移到 predicted_future_return 后面
            cols = list(out_df.columns)
            cols.remove('regime')
            insert_pos = cols.index('predicted_future_return') + 1 if 'predicted_future_return' in cols else len(cols)
            cols.insert(insert_pos, 'regime')
            out_df = out_df[cols]
            # 补充 bear 空仓日占位行（regime-aware 模式下 bear 日被跳过，这里补显示）
            if args.regime_aware:
                dates_ts = [pd.Timestamp(d).normalize() for d in dates_to_use]
                in_range_regime = regime_display_df[regime_display_df['dt'].isin(dates_ts)]
                bear_dates = in_range_regime[in_range_regime['regime'] == 'bear']['dt'].tolist()
                if bear_dates:
                    # 防止 out_df 存在重复列名导致 concat 失败，先去重
                    if out_df.columns.duplicated().any():
                        out_df = out_df.loc[:, ~out_df.columns.duplicated()]
                    # 为每个 bear 日建一行占位记录（只含关键列，其余列 concat 时自动填 NaN）
                    bear_rows = []
                    for bd in bear_dates:
                        bear_rows.append({
                            'dt': bd,
                            '代码': 'BEAR_EMPTY',
                            '股票名称': '空仓',
                            'predicted_future_return': pd.NA,
                            'regime': 'bear',
                        })
                    bear_df = pd.DataFrame(bear_rows)
                    # 合并并按日期排序（outer join 自动补齐缺失列为 NaN）
                    out_df = pd.concat([out_df, bear_df], ignore_index=True, sort=False)
                    out_df['dt'] = pd.to_datetime(out_df['dt'])
                    out_df = out_df.sort_values('dt').reset_index(drop=True)
                    print(f"  [regime-aware] 已补充 {len(bear_dates)} 天 bear 空仓占位行")
        out_dir = os.path.join(base_dir, 'data', 'predict')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(args.out))

        # 按语义族汇总 SHAP 贡献（每只 top_k 选股被哪一类语义推上去）
        # 滚动训练模式：逐日 coef 不同，单 coef 的 SHAP 不一致，故跳过族 SHAP
        fam_shap_df = None
        try:
            if use_rolling:
                print("  [族SHAP] 滚动训练模式逐日 cohort 不同，跳过族 SHAP 贡献汇总")
                raise RuntimeError("skip_rolling")
            family_map = load_alpha_families(cache_dir)
            if family_map and not combined_df.empty:
                fam_shap_df = compute_family_shap(factor_df, combined_df, predict_fn, family_map, top_k)
                if fam_shap_df is not None and not fam_shap_df.empty:
                    fam_cols = [c for c in fam_shap_df.columns if c.endswith('_贡献')]
                    # 单独保存详细族SHAP文件(含 model_raw_pred/baseline/最强因子/主推族)
                    if args.out:
                        fam_path = os.path.join(out_dir, os.path.basename(args.out).replace('.csv', '_family_shap.csv'))
                        fam_shap_df.to_csv(fam_path, index=False, encoding='utf-8-sig')
                        print(f"按族SHAP贡献已保存: {fam_path}")
                    # 打印最后一天 top_k 的族贡献摘要
                    last_dt = fam_shap_df['dt'].max()
                    last = fam_shap_df[fam_shap_df['dt'] == last_dt]
                    if not last.empty:
                        print(f"\n[族SHAP] {last_dt} 前{len(last)}只选股的语义族贡献:")
                        for _, r in last.iterrows():
                            top3 = sorted([(c.replace('_贡献',''), r[c]) for c in fam_cols],
                                           key=lambda x: abs(x[1]), reverse=True)[:3]
                            parts = [f"{nm}={v:+.5f}" for nm, v in top3]
                            print(f"  {r['代码']}  预测={r['predicted_future_return']:.5f}  "
                                  f"模型原始={r['model_raw_pred']:.5f}  基线={r['baseline_day_avg']:.5f}  "
                                  f"主推族={r.get('主推族','')}  | " + "  ".join(parts))
                    # 把族贡献 + 人均 + 主推族 并入主预测 CSV
                    per_cols = [c for c in fam_shap_df.columns if c.endswith('_人均')]
                    merge_cols = ['dt', '代码', '主推族'] + fam_cols + per_cols
                    fam_merge = fam_shap_df[merge_cols].copy()
                    fam_merge['dt'] = pd.to_datetime(fam_merge['dt'])
                    fam_merge['代码'] = fam_merge['代码'].astype(str)
                    out_df['dt'] = pd.to_datetime(out_df['dt']).dt.normalize()
                    out_df['代码'] = out_df['代码'].astype(str)
                    out_df = out_df.merge(fam_merge, on=['dt', '代码'], how='left')
                    # 列顺序: 主推族紧跟 predicted_future_return/regime, 族贡献+人均放最后
                    extra_cols = fam_cols + per_cols
                    base_order = [c for c in out_df.columns if c not in extra_cols and c != '主推族']
                    # 把主推族插到 predicted_future_return 之后(或 regime 之后)
                    insert_after = 'regime' if 'regime' in base_order and 'predicted_future_return' in base_order and base_order.index('regime') > base_order.index('predicted_future_return') else 'predicted_future_return'
                    if insert_after in base_order:
                        idx = base_order.index(insert_after) + 1
                        base_order = base_order[:idx] + ['主推族'] + base_order[idx:]
                    else:
                        base_order = base_order + ['主推族']
                    out_df = out_df[base_order + extra_cols]
        except Exception as e:
            if str(e) != "skip_rolling":
                print(f"  [族SHAP] 计算失败: {e}")

        out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存: {out_path}")

    return combined_df


if __name__ == '__main__':
    main()
