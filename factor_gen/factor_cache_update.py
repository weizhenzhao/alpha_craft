#!/usr/bin/env python3
"""
增量更新 factor_cache/factor_values.parquet（方案 A：训练与缓存解耦）。

在不做线性回归的前提下，对指定交易日重做与 factor_train_raw 一致的特征工程
（MAD → 行业+市值联合中性化 → 附加因子 → 指数因子 → b1），并追加写入 factor_cache。

依赖 factor_cache 中已有模型产物（须先跑过 factor_train_raw）：
  linear_weights.json, alpha_expressions.json, index_residualize_betas.csv 等

典型日流程:
  run_alphas191_incremental.py  →  factor_cache_update.py --dates latest  →  factor_predict.py

latest 行为:
  - 只对「最新交易日」做全量特征工程（缺则追加；--overwrite 则覆盖重算）
  - 对「前一交易日」若已在缓存中，仅回填 future_return，不重算因子（冻结历史持仓信号）

用法:
  python3 factor_cache_update.py --dates latest
  python3 factor_cache_update.py --last-days 3
  python3 factor_cache_update.py --dates 2026-06-05
  python3 factor_cache_update.py --dates latest --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

try:
    from factor_gen.factor_calculate import compute_future_return, load_and_prepare_data
    from factor_gen.factor_predict import _get_factor_values_path
    from factor_gen.factor_train_raw import (
        FACTOR_CACHE_DIR,
        _clip_X_by_mad,
        _init_neutralize_worker,
        _neutralize_one_col,
        add_extra_factors,
        add_index_beta_factors,
        add_index_market_factors,
        load_expr_list_from_cache,
    )
    from factor_gen.index_data import index_data_path
    from factor_gen.stock_data import stock_data_path
    from factor_gen.industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log, neutralize_by_industry_and_mcap, neutralize_batch_by_industry_and_mcap, get_industry_categories
except ImportError:
    from factor_calculate import compute_future_return, load_and_prepare_data
    from factor_predict import _get_factor_values_path
    from factor_train_raw import (
        FACTOR_CACHE_DIR,
        _clip_X_by_mad,
        _init_neutralize_worker,
        _neutralize_one_col,
        add_extra_factors,
        add_index_beta_factors,
        add_index_market_factors,
        load_expr_list_from_cache,
    )
    from index_data import index_data_path
    from stock_data import stock_data_path
    from industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log, neutralize_by_industry_and_mcap, neutralize_batch_by_industry_and_mcap, get_industry_categories


def _resolve_universe(args) -> str:
    import os
    return getattr(args, "universe", None) or os.environ.get("ALPHA_UNIVERSE", "csi800")


try:
    from jq_common import universe_factor_paths
except ImportError:
    universe_factor_paths = None


def load_valid_exprs_from_cache(cache_dir: str) -> list[tuple[int, str]]:
    """从 alpha_expressions.json 读取 [(alpha_idx, expression), ...]。"""
    expr_list = load_expr_list_from_cache(cache_dir)
    if not expr_list:
        raise FileNotFoundError(
            f"未找到 alpha_expressions.json，请先运行 factor_train_raw: {cache_dir}"
        )
    return [
        (int(item['alpha_idx']), str(item['expression']))
        for item in sorted(expr_list, key=lambda x: int(x['alpha_idx']))
    ]


def load_linear_weights_meta(cache_dir: str) -> dict:
    path = os.path.join(cache_dir, 'linear_weights.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 linear_weights.json，请先运行 factor_train_raw: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_trading_dates_from_data(data_csv: str) -> list[pd.Timestamp]:
    """从行情 CSV 取全部交易日（去重排序）。"""
    df = pd.read_csv(data_csv, encoding='utf-8-sig', usecols=['dt', '时间', '代码'], low_memory=False)
    date_col = 'dt' if 'dt' in df.columns else '时间'
    dt = pd.to_datetime(df[date_col].astype(str).str[:10])
    return sorted(dt.dropna().dt.normalize().unique())


def resolve_target_dates(
    *,
    data_csv: str,
    cache_dir: str,
    dates_arg: str | None,
    last_days: int | None,
    skip_existing: bool,
) -> tuple[list[pd.Timestamp], set[pd.Timestamp], list[pd.Timestamp]]:
    """解析待更新交易日列表。

    返回 (rebuild_targets, force_overwrite_dates, backfill_fr_dates)。

    latest 模式（默认，即不传 --dates/--last-days 或 --dates latest）：
      - 末日 T：缺失或 --overwrite 时全量重算特征；
      - 前一交易日 T-1：若已在缓存中，**只回填 future_return**（不重算因子，避免历史持仓漂移）；
        若 T-1 不在缓存，则并入 rebuild。
      这样既能在次日收盘价到齐后补回 T-1 的标签，又不会覆盖 T-1 的因子值。

    显式 --dates / --last-days：全部走全量重算；backfill_fr_dates 为空。
    force_overwrite_dates 仅作用于 rebuild 写入（删除旧行再追加）。
    """
    all_dates = get_trading_dates_from_data(data_csv)
    if not all_dates:
        raise ValueError(f"行情 CSV 无有效交易日: {data_csv}")

    force_overwrite: set[pd.Timestamp] = set()
    backfill_fr: list[pd.Timestamp] = []
    latest_mode = False

    if dates_arg and dates_arg.lower() != 'latest':
        targets = [pd.Timestamp(d.strip()).normalize() for d in dates_arg.split(',') if d.strip()]
    elif last_days is not None and last_days > 0:
        targets = all_dates[-last_days:]
    else:
        latest_mode = True
        targets = []  # 下面按 T / T-1 拆分

    existing_dates: set[pd.Timestamp] = set()
    try:
        path, fmt = _get_factor_values_path(cache_dir)
        if fmt == 'parquet':
            existing = pd.read_parquet(path, columns=['dt'])
        else:
            existing = pd.read_csv(path, encoding='utf-8-sig', usecols=['dt'])
        existing_dates = set(pd.to_datetime(existing['dt']).dt.normalize())
    except FileNotFoundError:
        pass

    if latest_mode:
        t_last = pd.Timestamp(all_dates[-1]).normalize()
        t_prev = pd.Timestamp(all_dates[-2]).normalize() if len(all_dates) >= 2 else None

        # 末日：缺则算；--overwrite（skip_existing=False）时强制重算
        if t_last not in existing_dates or not skip_existing:
            targets.append(t_last)
            force_overwrite.add(t_last)

        if t_prev is not None:
            if t_prev in existing_dates:
                # 已有因子：只回填次日收益，冻结持仓信号
                backfill_fr.append(t_prev)
            elif t_prev not in existing_dates:
                # 缓存缺口：不得不全量补算 T-1
                targets.append(t_prev)
                force_overwrite.add(t_prev)

        # 去重保序
        seen: set[pd.Timestamp] = set()
        uniq: list[pd.Timestamp] = []
        for d in targets:
            if d not in seen:
                seen.add(d)
                uniq.append(d)
        targets = uniq
        return targets, force_overwrite, backfill_fr

    if skip_existing and existing_dates:
        # 显式日期：已存在则跳过（除非调用方传了 overwrite→skip_existing=False）
        targets = [d for d in targets if d not in existing_dates]

    return targets, force_overwrite, backfill_fr


def backfill_future_return_in_cache(
    cache_dir: str,
    data_csv: str,
    dates: list[pd.Timestamp],
    *,
    dry_run: bool = False,
) -> dict:
    """仅更新已有缓存行的 future_return，不改动任何因子列。

    用行情全表按股票 shift(-1) 重算次日收益，写回指定交易日。
    """
    path, fmt = _get_factor_values_path(cache_dir)
    if fmt != 'parquet':
        raise ValueError(f"当前仅支持 parquet 回填，请先将 {path} 转为 parquet")

    date_set = {pd.Timestamp(d).normalize() for d in dates}
    t0 = time.time()
    existing = pd.read_parquet(path)
    read_sec = time.time() - t0
    dt_norm = pd.to_datetime(existing['dt']).dt.normalize()
    mask = dt_norm.isin(date_set)
    n_rows = int(mask.sum())
    if n_rows == 0:
        return {
            'path': path,
            'dates': [pd.Timestamp(d).strftime('%Y-%m-%d') for d in dates],
            'rows_updated': 0,
            'fr_filled': 0,
            'read_sec': read_sec,
        }

    df_full = load_and_prepare_data(data_csv)
    df_full = df_full.sort_values(['代码', 'dt']).copy()
    df_full['_fr'] = compute_future_return(df_full)
    src = df_full[['dt', '代码', '_fr']].copy()
    src['dt'] = pd.to_datetime(src['dt']).dt.normalize()
    src['代码'] = src['代码'].astype(str)
    lookup = src.set_index(['dt', '代码'])['_fr']

    idx = existing.index[mask]
    keys = list(
        zip(
            pd.to_datetime(existing.loc[idx, 'dt']).dt.normalize(),
            existing.loc[idx, '代码'].astype(str),
        )
    )
    new_fr = pd.Series([lookup.get(k, np.nan) for k in keys], index=idx)
    old_fr = existing.loc[idx, 'future_return']
    n_filled = int((old_fr.isna() & new_fr.notna()).sum())
    n_changed = int(((old_fr.fillna(1e9) - new_fr.fillna(1e9)).abs() > 1e-12).sum())

    stats = {
        'path': path,
        'dates': [pd.Timestamp(d).strftime('%Y-%m-%d') for d in dates],
        'rows_updated': n_rows,
        'fr_filled': n_filled,
        'fr_changed': n_changed,
        'fr_still_nan': int(new_fr.isna().sum()),
        'read_sec': read_sec,
    }
    if dry_run:
        return stats

    existing.loc[idx, 'future_return'] = new_fr.values
    t1 = time.time()
    existing.to_parquet(path, index=False)
    stats['write_sec'] = time.time() - t1
    return stats


def load_alpha_values_for_dates(
    alpha_dir: str,
    valid_exprs: list[tuple[int, str]],
    df: pd.DataFrame,
    *,
    strict_missing_dates: bool = False,
) -> pd.DataFrame:
    """仅加载 df 涉及交易日的 alpha 值，列名 alpha_{idx} 与训练缓存一致。

    strict_missing_dates=True（防呆，2026-09 引入）：
      当某因子文件存在、但在目标日期完全没有数据时，不再"置 0 继续"，
      而是抛错终止——置 0 会把全 0 脏行写进 factor_values.parquet，
      污染下游选股/SHAP/预测（2026-09-03 脏数据事故的根因）。
      正确做法是先跑 run_alphas191_incremental.py 补齐该日因子。
    """
    target_dates = set(pd.to_datetime(df['dt']).dt.normalize())
    X = pd.DataFrame(index=df.index)
    meta = df[['dt', '代码']].copy()
    meta['dt'] = pd.to_datetime(meta['dt']).dt.normalize()
    meta['代码'] = meta['代码'].astype(str)

    missing_by_date: dict[pd.Timestamp, list[str]] = {}
    for idx, alpha_name in valid_exprs:
        col = f'alpha_{idx}'
        path = os.path.join(alpha_dir, f'{alpha_name}.csv')
        if not os.path.exists(path):
            if strict_missing_dates:
                raise FileNotFoundError(
                    f"因子文件不存在: {path}。请先运行 run_alphas191_incremental.py "
                    f"生成该因子，或检查 --alpha-dir 是否正确。"
                )
            print(f"  警告: 因子文件不存在 {path}，{col} 置 0")
            X[col] = 0.0
            continue
        try:
            df_alpha = pd.read_csv(path, index_col=0)
            df_alpha.index = pd.to_datetime(df_alpha.index).normalize()
            sub = df_alpha.loc[df_alpha.index.isin(target_dates)]
            if sub.empty:
                if strict_missing_dates:
                    for d in sorted(target_dates):
                        missing_by_date.setdefault(d, []).append(alpha_name)
                    continue  # 先收集全部缺失，统一报错
                print(f"  警告: {alpha_name} 在目标日期无数据，{col} 置 0")
                X[col] = 0.0
                continue
            long_df = sub.stack().reset_index()
            long_df.columns = ['dt', '代码', 'alpha']
            long_df['dt'] = pd.to_datetime(long_df['dt']).dt.normalize()
            long_df['代码'] = long_df['代码'].astype(str)
            merged = meta.merge(long_df, on=['dt', '代码'], how='left')
            X[col] = merged['alpha'].values
        except Exception as e:
            if strict_missing_dates:
                raise RuntimeError(f"加载 {alpha_name} 失败: {e}（strict 模式，拒绝置 0 继续）")
            print(f"  警告: 加载 {alpha_name} 失败: {e}，{col} 置 0")
            X[col] = 0.0

    if strict_missing_dates and missing_by_date:
        lines = []
        for d, names in sorted(missing_by_date.items()):
            shown = ', '.join(names[:8]) + ('…' if len(names) > 8 else '')
            lines.append(f"  {d.strftime('%Y-%m-%d')}: 缺 {len(names)} 个因子 [{shown}]")
        raise ValueError(
            "alpha CSV 在目标日期无数据（拒绝写入全 0 脏行到 factor_values）：\n"
            + "\n".join(lines)
            + "\n请先运行 run_alphas191_incremental.py 补齐上述日期的因子，再重试本命令。"
        )
    return X


def build_processed_features(
    df: pd.DataFrame,
    *,
    df_history: pd.DataFrame | None = None,
    valid_exprs: list[tuple[int, str]],
    alpha_dir: str,
    base_dir: str,
    cache_dir: str,
    workers: int,
    mad_k: float,
    no_mad: bool,
    seed: int,
    index_excel: str | None,
    industry_categories: list[str] | None = None,
    allow_missing_alpha: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    对 df（仅含目标交易日）做与 factor_train_raw 一致的特征工程。
    返回 (factor_df, X_aligned)。

    allow_missing_alpha=False（默认，防呆）：目标日期在 alpha CSV 无数据时抛错拒写，
    防止全 0 脏行进入 factor_values.parquet（2026-09-03 事故根因）。
    """
    df = df.sort_values(['代码', 'dt']).copy()
    df['future_return'] = compute_future_return(df)

    csv_exprs = [(idx, name) for idx, name in valid_exprs if re.match(r'^alpha\d+$', name, re.I)]
    print(f"  从 CSV 加载 {len(csv_exprs)} 个 alpha 因子（缓存共 {len(valid_exprs)} 列特征）...")
    X = load_alpha_values_for_dates(
        alpha_dir, csv_exprs, df,
        strict_missing_dates=not allow_missing_alpha,
    )
    cols = [f'alpha_{idx}' for idx, _ in csv_exprs]
    expr_records = list(csv_exprs)
    X = X[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X = X.clip(-1e10, 1e10)

    if not no_mad:
        X = _clip_X_by_mad(X, df, cols, k=mad_k, n_workers=workers)
        print(f"  MAD 截断 (k={mad_k}): {len(cols)} 个因子")
    else:
        print("  MAD 截断: 已禁用 (--no-mad)")

    print("  行业/市值中性化（批量向量化，等价逐列 OLS）...")
    df_work = df[['dt', '代码']].copy()
    df_work['行业类型'] = get_industry_for_df(df_work, base_dir, verbose=False)
    if '总市值(万元)' in df.columns:
        df_work['总市值(万元)'] = pd.to_numeric(df['总市值(万元)'], errors='coerce').fillna(0).values
    else:
        df_work['总市值(万元)'] = 0.0

    df_work[cols] = X[cols].values
    X_neutral = neutralize_batch_by_industry_and_mcap(
        df_work, cols, '行业类型', '总市值(万元)', 'dt'
    )
    for col in cols:
        X[col] = X_neutral[col].values

    X, expr_records = add_extra_factors(
        df, X, expr_records, base_dir, industry_categories=industry_categories,
    )
    X, expr_records = add_index_market_factors(df, X, expr_records, base_dir, excel_path=index_excel)

    betas_path = os.path.join(cache_dir, 'index_residualize_betas.csv')
    if os.path.exists(betas_path):
        betas_df = pd.read_csv(betas_path, encoding='utf-8-sig')
        X, expr_records = add_index_beta_factors(df, X, expr_records, betas_df)
    else:
        print(f"  警告: 未找到 {betas_path}，跳过指数残差 b1 特征")

    if len(expr_records) != len(valid_exprs):
        raise ValueError(
            f"特征列数 {len(expr_records)} 与 "
            f"alpha_expressions.json ({len(valid_exprs)}) 不一致"
        )

    if len(expr_records) != len(valid_exprs):
        raise ValueError(
            f"特征列数 {len(expr_records)} 与 alpha_expressions.json ({len(valid_exprs)}) 不一致，"
            "请检查因子列表是否与训练时相同"
        )

    idx = X.index.intersection(df.index)
    factor_df = df.loc[idx, ['dt', '代码']].copy()
    factor_df = factor_df.join(X.loc[idx], how='left')
    factor_df['future_return'] = df.loc[idx, 'future_return'].values
    # 行业类型：中性化时已算好(df_work)，写入 parquet 供下游(可视化/选股)使用。
    # 总市值(万元) 不写入：与 factor_train_raw.save_factor_cache 的全量 schema 对齐
    # （UI 市值从 predict csv / jq panel 读取，历史缓存无此列，写入会导致 schema 校验拒绝）。
    factor_df['行业类型'] = df_work.loc[factor_df.index, '行业类型'].values
    return factor_df, X.loc[idx]


def append_factor_values(
    cache_dir: str,
    new_rows: pd.DataFrame,
    overwrite_dates: set[pd.Timestamp],
    *,
    dry_run: bool = False,
) -> dict:
    """追加/覆盖写入 factor_values.parquet。"""
    path, fmt = _get_factor_values_path(cache_dir)
    if fmt != 'parquet':
        raise ValueError(f"当前仅支持 parquet 增量更新，请先将 {path} 转为 parquet")

    t0 = time.time()
    existing = pd.read_parquet(path)
    read_sec = time.time() - t0

    if overwrite_dates:
        dt_norm = pd.to_datetime(existing['dt']).dt.normalize()
        keep_mask = ~dt_norm.isin(overwrite_dates)
        n_drop = int((~keep_mask).sum())
        existing = existing.loc[keep_mask].copy()
    else:
        n_drop = 0

    if list(new_rows.columns) != list(existing.columns):
        missing = [c for c in existing.columns if c not in new_rows.columns]
        extra = [c for c in new_rows.columns if c not in existing.columns]
        raise ValueError(
            '增量特征 schema 与缓存不一致，已拒绝写入 '
            f'(missing={missing[:5]}, extra={extra[:5]}, '
            f'new={len(new_rows.columns)}列, cache={len(existing.columns)}列)'
        )
    new_rows = new_rows[existing.columns]

    combined = pd.concat([existing, new_rows], ignore_index=True)
    combined = combined.sort_values(['dt', '代码']).reset_index(drop=True)

    stats = {
        'path': path,
        'rows_before': len(existing) + n_drop,
        'rows_dropped': n_drop,
        'rows_added': len(new_rows),
        'rows_after': len(combined),
        'read_sec': read_sec,
    }

    if dry_run:
        return stats

    t1 = time.time()
    combined.to_parquet(path, index=False)
    stats['write_sec'] = time.time() - t1
    return stats


def main():
    parser = argparse.ArgumentParser(description='增量更新 factor_cache/factor_values.parquet')
    parser.add_argument('--data-csv', type=str, default=None, help='行情 CSV')
    parser.add_argument('--alpha-dir', type=str, default=None, help='Alphas191 因子目录')
    parser.add_argument('--cache-dir', type=str, default=None, help=f'缓存目录，默认 {FACTOR_CACHE_DIR}')
    parser.add_argument('--dates', type=str, default='latest',
                        help='待更新日期：latest 或逗号分隔如 2026-06-05,2026-06-06')
    parser.add_argument('--last-days', type=int, default=None,
                        help='更新最近 N 个交易日（覆盖 --dates latest）')
    parser.add_argument('--overwrite', action='store_true',
                        help='目标日期已存在时覆盖重算（默认跳过已有日期）')
    parser.add_argument('--workers', type=int, default=4, help='MAD/中性化并行进程数（默认 4，适配 8GB 内存）')
    parser.add_argument('--no-mad', action='store_true', help='禁用 MAD 截断')
    parser.add_argument('--mad-k', type=float, default=3.0, help='MAD 截断系数')
    parser.add_argument('--allow-missing-alpha', action='store_true',
                        help='目标日期在 alpha CSV 无数据时置 0 继续（危险：会写入全 0 脏行，'
                             '仅限明确知晓后果的调试场景；默认抛错拒写）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--index-excel', type=str, default=None, help='指数日频数据（默认 jq csv）')
    parser.add_argument('--universe', default=None,
                        help='universe: csi800|csi300|csi500（默认 csi800，读 ALPHA_UNIVERSE）。'
                             '决定默认 cache_dir/alpha_dir/data_csv/index_excel 路径。')
    parser.add_argument('--dry-run', action='store_true', help='只计算不写盘')
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    universe = _resolve_universe(args)
    fp = universe_factor_paths(universe) if universe_factor_paths else None
    cache_dir = args.cache_dir or (fp["cache_dir"] if fp else os.path.join(base_dir, FACTOR_CACHE_DIR))
    data_csv = args.data_csv or stock_data_path(base_dir, universe=universe)
    alpha_dir = args.alpha_dir or (fp["alpha_dir"] if fp else os.path.join(base_dir, 'alphas', 'Alphas191', '2026'))
    index_excel = args.index_excel or index_data_path(base_dir, universe=universe)

    print("=" * 60)
    print("factor_cache 增量更新")
    print("=" * 60)

    valid_exprs = load_valid_exprs_from_cache(cache_dir)
    linear_meta = load_linear_weights_meta(cache_dir)
    n_coef = len(linear_meta.get('coef', []))
    mfc = list(linear_meta.get('model_feature_columns') or [])
    expr_cols = {f"alpha_{idx}" for idx, _ in valid_exprs}
    # 允许缓存列多于固定线性入模列（如 指数残差b1 仅作滚动候选、in_model=False）
    if mfc:
        if len(mfc) != n_coef:
            raise ValueError(
                f"linear_weights 的 coef ({n_coef}) 与 model_feature_columns ({len(mfc)}) 不一致，"
                "请先重新运行 factor_train_raw"
            )
        missing = [c for c in mfc if c not in expr_cols]
        if missing:
            raise ValueError(
                f"linear_weights.model_feature_columns 含缓存中不存在的列 {missing[:5]}…，"
                "请先重新运行 factor_train_raw"
            )
    elif n_coef != len(valid_exprs):
        raise ValueError(
            f"linear_weights 系数数 ({n_coef}) 与 alpha_expressions ({len(valid_exprs)}) 不一致，"
            "请先重新运行 factor_train_raw"
        )
    if n_coef != len(valid_exprs):
        print(
            f"  提示: 固定线性入模 {n_coef} 列，缓存特征 {len(valid_exprs)} 列"
            f"（差额为未入模特征，可继续增量更新）"
        )
    # 中性化方法一致性：当前代码用行业+市值联合中性化，旧缓存（序贯两步法）
    # 缺 neutralize_method 字段，需重训否则因子值与权重不匹配。
    cached_method = linear_meta.get('neutralize_method')
    if cached_method != 'industry_mcap_joint':
        raise ValueError(
            f"linear_weights.json 的 neutralize_method={cached_method!r} 与当前代码"
            f"（industry_mcap_joint 联合中性化）不一致。请先重新运行 factor_train_raw "
            f"重训权重，再跑 factor_cache_update。"
        )
    print(f"  universe: {universe}")
    print(f"  缓存目录: {cache_dir}")
    print(f"  缓存特征: {len(valid_exprs)}（固定线性入模 {n_coef}）")
    print(f"  中性化方法: {cached_method}")

    target_dates, force_overwrite, backfill_fr_dates = resolve_target_dates(
        data_csv=data_csv,
        cache_dir=cache_dir,
        dates_arg=None if args.last_days else args.dates,
        last_days=args.last_days,
        skip_existing=not args.overwrite,
    )

    if backfill_fr_dates:
        bf_str = ', '.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in backfill_fr_dates)
        print(f"\n[0/3] 回填 future_return（不重算因子）: {bf_str}")
        bf_stats = backfill_future_return_in_cache(
            cache_dir, data_csv, backfill_fr_dates, dry_run=args.dry_run,
        )
        print(
            f"  {'将' if args.dry_run else '已'}更新 {bf_stats['rows_updated']} 行: "
            f"新填 NaN→值 {bf_stats['fr_filled']}，数值变化 {bf_stats.get('fr_changed', 0)}，"
            f"仍为 NaN {bf_stats['fr_still_nan']}"
            + (f"（写盘 {bf_stats['write_sec']:.1f}s）" if 'write_sec' in bf_stats else "")
        )

    if not target_dates:
        if backfill_fr_dates:
            print("\n" + "=" * 60)
            print("完成（仅回填 future_return，无新特征日）")
            print("=" * 60)
            return
        print("  无需更新：目标日期均已存在于 factor_values")
        return

    date_str = ', '.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in target_dates)
    print(f"  待全量重算交易日 ({len(target_dates)}): {date_str}")

    print("\n[1/3] 加载行情...")
    t0 = time.time()
    df_full = load_and_prepare_data(data_csv)
    target_set = {pd.Timestamp(d).normalize() for d in target_dates}
    df = df_full[pd.to_datetime(df_full['dt']).dt.normalize().isin(target_set)].copy()
    if df.empty:
        raise ValueError(f"目标日期在行情数据中无记录: {date_str}")
    print(f"  行情行数: {len(df)}（{time.time() - t0:.1f}s）")

    print("\n[2/3] 特征工程...")
    t1 = time.time()
    try:
        full_industry = get_industry_for_df(df_full[['dt', '代码']], base_dir, verbose=False)
        industry_categories = get_industry_categories(base_dir)
        has_sector_breadth = any(
            e.startswith('板块涨跌幅_') or e.startswith('板块上涨家数占比_')
            for _, e in valid_exprs
        )
        if has_sector_breadth:
            missing = set(full_industry.dropna().unique()) - set(industry_categories)
            if missing:
                print(f"  警告: 数据中存在未在固定类别里的行业 {missing}，将被归到全 0 列")

        factor_df, _ = build_processed_features(
            df,
            df_history=df_full,
            valid_exprs=valid_exprs,
            alpha_dir=alpha_dir,
            base_dir=base_dir,
            cache_dir=cache_dir,
            workers=args.workers,
            mad_k=args.mad_k,
            no_mad=args.no_mad,
            seed=args.seed,
            index_excel=index_excel,
            industry_categories=industry_categories,
            allow_missing_alpha=args.allow_missing_alpha,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        if '拒绝写入全 0 脏行' in str(e) or 'strict 模式' in str(e) or '因子文件不存在' in str(e):
            print("\n" + "=" * 60)
            print("中止：alpha 因子数据缺失（未写入任何数据）")
            print("=" * 60)
            raise SystemExit(
                f"\n{e}\n\n"
                f"修复方法: 先补齐 alpha 因子再更新缓存：\n"
                f"  cd factor_gen && python3 run_alphas191_incremental.py "
                f"--universe {universe} --workers 6 --alpha <因子列表>\n"
                f"（新版会自动检测并补齐 alpha CSV 相对行情 panel 的日期缺口）\n"
                f"然后重跑本命令。如确要置 0 继续（危险），加 --allow-missing-alpha。"
            )
        raise
    print(f"  生成特征: {len(factor_df)} 行 × {len(factor_df.columns)} 列（{time.time() - t1:.1f}s）")
    for d in target_dates:
        n = int((pd.to_datetime(factor_df['dt']).dt.normalize() == d).sum())
        fr_na = factor_df.loc[pd.to_datetime(factor_df['dt']).dt.normalize() == d, 'future_return'].isna().sum()
        print(f"    {pd.Timestamp(d).date()}: {n} 只股票, future_return NaN={fr_na}")

    print("\n[3/3] 写入 factor_values...")
    # latest：force_overwrite 通常只有末日；显式 --overwrite 时覆盖本次 rebuild 的全部日期
    overwrite_set = (target_set if args.overwrite else set()) | force_overwrite
    if not args.overwrite:
        # 新日期追加；若 cache 不存在则报错
        try:
            _get_factor_values_path(cache_dir)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"{e}。首次使用请先运行 factor_train_raw 生成完整 factor_cache"
            ) from e

    stats = append_factor_values(
        cache_dir,
        factor_df,
        overwrite_set,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("  [dry-run] 未写盘")
    print(
        f"  {'将' if args.dry_run else '已'}更新 {stats['path']}: "
        f"删除 {stats['rows_dropped']} 行, 追加 {stats['rows_added']} 行, "
        f"合计 {stats['rows_after']} 行"
    )
    if not args.dry_run and 'write_sec' in stats:
        print(f"  读 parquet {stats['read_sec']:.1f}s, 写 parquet {stats['write_sec']:.1f}s")

    print("\n" + "=" * 60)
    print("完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
