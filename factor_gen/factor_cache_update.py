#!/usr/bin/env python3
"""
增量更新 factor_cache/factor_values.parquet（方案 A：训练与缓存解耦）。

在不做线性回归的前提下，对指定交易日重做与 factor_train_raw 一致的特征工程
（MAD → 行业+市值联合中性化 → 附加因子 → 指数因子 → b1），并追加写入 factor_cache。

依赖 factor_cache 中已有模型产物（须先跑过 factor_train_raw）：
  linear_weights.json, alpha_expressions.json, index_residualize_betas.csv 等

典型日流程:
  run_alphas191_incremental.py  →  factor_cache_update.py --dates latest  →  factor_predict.py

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
    from factor_gen.industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log, neutralize_by_industry_and_mcap, get_industry_categories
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
    from industry_neutralize import get_industry_for_df, neutralize_by_industry, neutralize_by_mcap_log, neutralize_by_industry_and_mcap, get_industry_categories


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
) -> tuple[list[pd.Timestamp], set[pd.Timestamp]]:
    """解析待更新交易日列表。

    返回 (targets, force_overwrite_dates)。

    latest 模式（默认，即不传 --dates/--last-days 或 --dates latest）：取最后 2 个交易日，
    并把它们加入 force_overwrite_dates，确保前一交易日的 future_return 能用最新交易日
    收盘价回填——compute_future_return 用 shift(-1) 取次日收盘，只算末日时 df 里没有次日
    必为 NaN，且 latest 模式从不回填前一天。强制覆盖倒数两天可让前一天的 future_return
    在次日数据到达后被补回，同时避免追加产生重复行。

    显式 --dates / --last-days：行为不变，force_overwrite_dates 为空。
    """
    all_dates = get_trading_dates_from_data(data_csv)
    if not all_dates:
        raise ValueError(f"行情 CSV 无有效交易日: {data_csv}")

    force_overwrite: set[pd.Timestamp] = set()
    if dates_arg and dates_arg.lower() != 'latest':
        targets = [pd.Timestamp(d.strip()).normalize() for d in dates_arg.split(',') if d.strip()]
    elif last_days is not None and last_days > 0:
        targets = all_dates[-last_days:]
    else:
        # latest：取最后 2 个交易日，强制覆盖以回填前一交易日的 future_return
        targets = all_dates[-2:] if len(all_dates) >= 2 else list(all_dates)
        force_overwrite = {pd.Timestamp(d).normalize() for d in targets}

    if skip_existing:
        try:
            path, fmt = _get_factor_values_path(cache_dir)
            if fmt == 'parquet':
                existing = pd.read_parquet(path, columns=['dt'])
            else:
                existing = pd.read_csv(path, encoding='utf-8-sig', usecols=['dt'])
            existing_dates = set(pd.to_datetime(existing['dt']).dt.normalize())
            # force_overwrite 的日期必须重算（即使已存在），其余按 skip_existing 跳过
            targets = [d for d in targets if d not in existing_dates or d in force_overwrite]
        except FileNotFoundError:
            pass

    return targets, force_overwrite


def load_alpha_values_for_dates(
    alpha_dir: str,
    valid_exprs: list[tuple[int, str]],
    df: pd.DataFrame,
) -> pd.DataFrame:
    """仅加载 df 涉及交易日的 alpha 值，列名 alpha_{idx} 与训练缓存一致。"""
    target_dates = set(pd.to_datetime(df['dt']).dt.normalize())
    X = pd.DataFrame(index=df.index)
    meta = df[['dt', '代码']].copy()
    meta['dt'] = pd.to_datetime(meta['dt']).dt.normalize()
    meta['代码'] = meta['代码'].astype(str)

    for idx, alpha_name in valid_exprs:
        col = f'alpha_{idx}'
        path = os.path.join(alpha_dir, f'{alpha_name}.csv')
        if not os.path.exists(path):
            print(f"  警告: 因子文件不存在 {path}，{col} 置 0")
            X[col] = 0.0
            continue
        try:
            df_alpha = pd.read_csv(path, index_col=0)
            df_alpha.index = pd.to_datetime(df_alpha.index).normalize()
            sub = df_alpha.loc[df_alpha.index.isin(target_dates)]
            if sub.empty:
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
            print(f"  警告: 加载 {alpha_name} 失败: {e}，{col} 置 0")
            X[col] = 0.0

    return X


def build_processed_features(
    df: pd.DataFrame,
    *,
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    对 df（仅含目标交易日）做与 factor_train_raw 一致的特征工程。
    返回 (factor_df, X_aligned)。
    """
    df = df.sort_values(['代码', 'dt']).copy()
    df['future_return'] = compute_future_return(df)

    csv_exprs = [(idx, name) for idx, name in valid_exprs if re.match(r'^alpha\d+$', name, re.I)]
    print(f"  从 CSV 加载 {len(csv_exprs)} 个 alpha 因子（缓存共 {len(valid_exprs)} 列特征）...")
    X = load_alpha_values_for_dates(alpha_dir, csv_exprs, df)
    cols = [f'alpha_{idx}' for idx, _ in csv_exprs]
    expr_records = list(csv_exprs)
    X = X[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X = X.clip(-1e10, 1e10)

    if not no_mad:
        X = _clip_X_by_mad(X, df, cols, k=mad_k, n_workers=workers)
        print(f"  MAD 截断 (k={mad_k}): {len(cols)} 个因子")
    else:
        print("  MAD 截断: 已禁用 (--no-mad)")

    n_neutral_workers = min(workers or 4, len(cols), os.cpu_count() or 4)
    print(
        f"  行业/市值中性化"
        f"{'（' + str(n_neutral_workers) + ' 进程）' if n_neutral_workers > 1 else ''}..."
    )
    df_work = df[['dt', '代码']].copy()
    df_work['行业类型'] = get_industry_for_df(df_work, base_dir, verbose=False)
    if '总市值(万元)' in df.columns:
        df_work['总市值(万元)'] = pd.to_numeric(df['总市值(万元)'], errors='coerce').fillna(0).values
    else:
        df_work['总市值(万元)'] = 0.0

    if n_neutral_workers <= 1:
        for col in cols:
            df_work['_val'] = X[col].values
            neutralized = neutralize_by_industry_and_mcap(
                df_work, '_val', '行业类型', '总市值(万元)', 'dt'
            )
            X[col] = neutralized.values
    else:
        tasks = [(col, X[col].values.copy()) for col in cols]
        with Pool(processes=n_neutral_workers, initializer=_init_neutralize_worker, initargs=(df_work, seed)) as pool:
            results = pool.map(_neutralize_one_col, tasks)
        for col, values in results:
            X[col] = values

    has_sector_breadth = any(
        e.startswith('板块涨跌幅_') or e.startswith('板块上涨家数占比_')
        for _, e in valid_exprs
    )
    X, expr_records = add_extra_factors(
        df, X, expr_records, base_dir, industry_categories=industry_categories,
        include_sector_breadth=has_sector_breadth,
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
            f"特征列数 {len(expr_records)} 与 alpha_expressions.json ({len(valid_exprs)}) 不一致，"
            "请检查因子列表是否与训练时相同"
        )

    idx = X.index.intersection(df.index)
    factor_df = df.loc[idx, ['dt', '代码']].copy()
    factor_df = factor_df.join(X.loc[idx], how='left')
    factor_df['future_return'] = df.loc[idx, 'future_return'].values
    # 行业类型 / 总市值：中性化时已算好(df_work)，写入 parquet 供下游(可视化/选股)使用
    factor_df['行业类型'] = df_work.loc[factor_df.index, '行业类型'].values
    if '总市值(万元)' in df_work.columns:
        factor_df['总市值(万元)'] = df_work.loc[factor_df.index, '总市值(万元)'].values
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

    new_rows = new_rows.reindex(columns=existing.columns)
    for col in existing.columns:
        if col not in new_rows.columns:
            new_rows[col] = np.nan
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
    parser.add_argument('--workers', type=int, default=16, help='MAD/中性化并行进程数')
    parser.add_argument('--no-mad', action='store_true', help='禁用 MAD 截断')
    parser.add_argument('--mad-k', type=float, default=3.0, help='MAD 截断系数')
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
    if n_coef != len(valid_exprs):
        raise ValueError(
            f"linear_weights 系数数 ({n_coef}) 与 alpha_expressions ({len(valid_exprs)}) 不一致，"
            "请先重新运行 factor_train_raw"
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
    print(f"  因子数量: {len(valid_exprs)}（与 linear_weights 一致）")
    print(f"  中性化方法: {cached_method}")

    target_dates, force_overwrite = resolve_target_dates(
        data_csv=data_csv,
        cache_dir=cache_dir,
        dates_arg=None if args.last_days else args.dates,
        last_days=args.last_days,
        skip_existing=not args.overwrite,
    )
    if not target_dates:
        print("  无需更新：目标日期均已存在于 factor_values")
        return

    date_str = ', '.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in target_dates)
    print(f"  待更新交易日 ({len(target_dates)}): {date_str}")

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
    # 行业 one-hot 类别由行业源决定（INDUSTRY_SOURCE=sw 用申万 28 类，否则聚宽 11 类）
    full_industry = get_industry_for_df(df_full[['dt', '代码']], base_dir, verbose=False)
    industry_categories = get_industry_categories(base_dir)
    # 固定类别列表只用于生成板块宽表（板块涨跌幅_{cat} / 板块上涨家数占比_{cat}）；
    # 当前缓存不含板块宽表时，类别不匹配不影响特征（中性化用实际行业名做哑变量，不依赖固定类别），
    # 此时静默，避免"将被归到全 0 列"的误报。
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
    )
    print(f"  生成特征: {len(factor_df)} 行 × {len(factor_df.columns)} 列（{time.time() - t1:.1f}s）")
    for d in target_dates:
        n = int((pd.to_datetime(factor_df['dt']).dt.normalize() == d).sum())
        fr_na = factor_df.loc[pd.to_datetime(factor_df['dt']).dt.normalize() == d, 'future_return'].isna().sum()
        print(f"    {pd.Timestamp(d).date()}: {n} 只股票, future_return NaN={fr_na}")

    print("\n[3/3] 写入 factor_values...")
    # latest 模式强制覆盖倒数两天（force_overwrite）以回填前一天 future_return；
    # 其余日期仅在 --overwrite 时覆盖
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
