#!/usr/bin/env python3
"""
因子筛选：根据 IC、ICIR、相关性等条件筛选因子，输出过滤后的表达式列表。
支持两种模式：
1. 从 factor_cache 读取已计算的因子值
2. 从原始行情 CSV 计算 alpha（使用 pivot_table 面板形式，与 factor_calculate 一致）

用法:
  python -m factor_gen.factor_filter
  python -m factor_gen.factor_filter --data-csv data/getMktEqud.csv  # 从原始数据计算
  python -m factor_gen.factor_filter --min-ic 0.02 --max-correlation 0.9
  python -m factor_gen.factor_filter --top-n 10 --by icir
"""

import os
import json
import argparse
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np

FACTOR_CACHE_DIR = 'factor_cache'

try:
    from .factor_calculate import load_and_prepare_data, long_to_panel, compute_future_return
except ImportError:
    from factor_calculate import load_and_prepare_data, long_to_panel, compute_future_return

try:
    from .factor_calculate_batch import ExtendedAlphaExpressionParser
except ImportError:
    try:
        from factor_calculate_batch import ExtendedAlphaExpressionParser
    except ImportError:
        ExtendedAlphaExpressionParser = None


def _panel_result_to_series(panel_result: pd.DataFrame, df_long: pd.DataFrame) -> pd.Series:
    """将面板格式 (dt, 代码) 转为与长表 df 对齐的 Series，与 factor_train_raw 一致"""
    if panel_result is None or panel_result.size == 0:
        return None
    s = panel_result.stack()
    s.index.names = ['dt', '代码']
    df_multi = df_long.set_index(['dt', '代码']).index
    return s.reindex(df_multi).set_axis(df_long.index)


def _compute_alpha_chunk(args):
    """多进程 worker：计算一批 alpha 因子值。args = (chunk, df_path, panel_path)。"""
    chunk, df_path, panel_path = args
    df = pd.read_pickle(df_path)
    with open(panel_path, 'rb') as f:
        panel = pickle.load(f)
    try:
        from .factor_calculate_batch import ExtendedAlphaExpressionParser
    except ImportError:
        from factor_calculate_batch import ExtendedAlphaExpressionParser
    parser = ExtendedAlphaExpressionParser()
    results = []
    for item in chunk:
        if isinstance(item, dict):
            idx = item.get('alpha_idx', len(results))
            expr = item.get('expression', '')
        else:
            idx = len(results)
            expr = str(item)
        if not expr or not expr.strip():
            continue
        try:
            result = parser.create_alpha_function_panel(expr.strip(), panel)
            if result is not None and result.size > 0:
                s = _panel_result_to_series(result, df)
                if s is not None and len(s) > 0:
                    results.append((idx, expr.strip(), s.values))
        except Exception:
            pass
    return results


def compute_alpha_from_data(
    data_csv: str,
    expr_list: list,
    sample: int = None,
    n_workers: int = 1,
) -> tuple:
    """
    从原始行情数据计算 alpha 因子值。使用 pivot_table 转为面板（与 factor_calculate 一致），
    再调用 create_alpha_function_panel 计算各因子。
    Returns:
        (df_long, alpha_cols): df_long 含 dt, 代码, future_return, alpha_0, alpha_1, ...
    """
    if ExtendedAlphaExpressionParser is None:
        raise ImportError("需要 factor_calculate_batch.ExtendedAlphaExpressionParser")
    df = load_and_prepare_data(data_csv)
    df = df.sort_values(['代码', 'dt'])
    df['future_return'] = compute_future_return(df)
    if sample and sample > 0:
        df = df.head(sample)
    # pivot_table 转为面板（与 factor_calculate.long_to_panel 一致）
    panel = long_to_panel(df)
    alpha_cols = []

    if n_workers > 1 and len(expr_list) > 1:
        # 多进程模式
        _df_path = os.path.join(tempfile.gettempdir(), f'factor_filter_df_{os.getpid()}.pkl')
        _panel_path = os.path.join(tempfile.gettempdir(), f'factor_filter_panel_{os.getpid()}.pkl')
        df.to_pickle(_df_path)
        with open(_panel_path, 'wb') as f:
            pickle.dump(panel, f)
        try:
            n_workers = min(n_workers, len(expr_list), os.cpu_count() or 8)
            chunk_size = max(1, (len(expr_list) + n_workers - 1) // n_workers)
            chunks = [expr_list[i:i + chunk_size] for i in range(0, len(expr_list), chunk_size)]
            task_args = [(chunk, _df_path, _panel_path) for chunk in chunks]
            all_results = []
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                for chunk_results in executor.map(_compute_alpha_chunk, task_args):
                    all_results.extend(chunk_results)
        finally:
            for p in (_df_path, _panel_path):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
        for idx, expr, values in sorted(all_results, key=lambda x: x[0]):
            col = f'alpha_{idx}'
            df[col] = values
            alpha_cols.append(col)
    else:
        # 串行模式
        parser = ExtendedAlphaExpressionParser()
        for item in expr_list:
            idx = item.get('alpha_idx', len(alpha_cols))
            expr = item.get('expression', '')
            if not expr or not expr.strip():
                continue
            try:
                result = parser.create_alpha_function_panel(expr.strip(), panel)
                if result is not None and result.size > 0:
                    s = _panel_result_to_series(result, df)
                    if s is not None and len(s) > 0:
                        col = f'alpha_{idx}'
                        df[col] = s.values
                        alpha_cols.append(col)
            except Exception:
                pass
    df = df.replace([np.inf, -np.inf], np.nan)
    return df, alpha_cols


def load_factor_data(cache_dir: str, sample: int = None) -> tuple:
    """加载因子值与 alpha 列。优先 parquet（更快），其次 csv。"""
    try:
        from factor_gen.factor_predict import _get_factor_values_path
    except ImportError:
        from factor_predict import _get_factor_values_path
    factor_path, fmt = _get_factor_values_path(cache_dir)

    scale_path = os.path.join(cache_dir, 'scaling_params.csv')
    alpha_cols = []
    if os.path.exists(scale_path):
        scale_df = pd.read_csv(scale_path, encoding='utf-8-sig')
        alpha_cols = [c for c in scale_df['column'] if c.startswith('alpha_')]
    if fmt == 'parquet':
        try:
            import pyarrow.parquet as pq
            all_cols = pq.ParquetFile(factor_path).schema.names
        except Exception:
            all_cols = pd.read_parquet(factor_path).columns.tolist()
    else:
        all_cols = pd.read_csv(factor_path, nrows=0).columns.tolist()
    if not alpha_cols:
        alpha_cols = sorted([c for c in all_cols if c.startswith('alpha_')],
                             key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
    usecols = [c for c in ['dt', '代码', 'future_return'] + alpha_cols if c in all_cols]
    alpha_cols = [c for c in alpha_cols if c in all_cols]

    if fmt == 'parquet':
        df = pd.read_parquet(factor_path, columns=usecols)
        if sample and sample > 0:
            df = df.head(sample)
    else:
        if sample and sample > 0:
            df = pd.read_csv(factor_path, encoding='utf-8-sig', usecols=usecols, nrows=sample)
        else:
            df = pd.read_csv(factor_path, encoding='utf-8-sig', usecols=usecols)
    df['dt'] = pd.to_datetime(df['dt'])
    df = df.replace([np.inf, -np.inf], np.nan)
    return df, alpha_cols


def _daily_ics_from_eval(eval_df: pd.DataFrame) -> list:
    """① 按日分组，计算每日 alpha 与 future_return 的 Spearman 相关，返回 IC 列表。"""
    daily_ics = []
    for dt, g in eval_df.groupby('dt'):  # 按日分组
        if len(g) < 2:  # 当日样本少于 2 个无法算相关，跳过
            continue
        ic = g['alpha'].corr(g['future_return'], method='spearman')
        if not (np.isnan(ic) or np.isinf(ic)):  # 有效 IC 才加入列表
            daily_ics.append(ic)
    return daily_ics


def compute_ic_icir(df: pd.DataFrame, alpha_col: str) -> tuple:
    """② 计算因子 IC 与 ICIR：按日算 Spearman IC，mean_ic、icir=mean/std。"""
    eval_df = df[['dt', '代码', 'future_return']].copy()
    eval_df['alpha'] = df[alpha_col].values
    eval_df = eval_df.dropna(how='any')
    if len(eval_df) < 2:
        return np.nan, np.nan
    daily_ics = _daily_ics_from_eval(eval_df[['dt', 'alpha', 'future_return']])
    if not daily_ics:
        return np.nan, np.nan
    mean_ic = float(np.mean(daily_ics))
    # 样本标准差 ddof=1，与 ICIR 常用定义一致
    std_ic = float(np.std(daily_ics, ddof=1)) if len(daily_ics) > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 0 else (0.0 if daily_ics else np.nan)
    return mean_ic, icir


def compute_ic_icir_by_year(df: pd.DataFrame, alpha_col: str) -> dict:
    """计算单因子各年份的 IC 与 ICIR。返回 {year: (ic, icir)}"""
    eval_df = df[['dt', '代码', 'future_return']].copy()
    eval_df['alpha'] = df[alpha_col].values
    eval_df = eval_df.dropna(how='any')
    if 'dt' not in eval_df.columns:
        return {}
    eval_df['year'] = pd.to_datetime(eval_df['dt']).dt.year
    result = {}
    for year, sub in eval_df.groupby('year'):
        if len(sub) < 2:
            continue
        daily_ics = []
        for dt, g in sub.groupby('dt'):
            if len(g) < 2:
                continue
            ic = g['alpha'].corr(g['future_return'], method='spearman')
            if not (np.isnan(ic) or np.isinf(ic)):
                daily_ics.append(ic)
        if not daily_ics:
            result[year] = (np.nan, np.nan)
        else:
            mean_ic = float(np.mean(daily_ics))
            std_ic = float(np.std(daily_ics, ddof=1)) if len(daily_ics) > 1 else 0.0
            icir = (mean_ic / std_ic) if std_ic > 0 else (0.0 if daily_ics else np.nan)
            result[year] = (mean_ic, icir)
    return result


def load_expr_list_from_target_ic(target_ic_file: str) -> list:
    """从 target_ic.txt 读取 alpha 因子。格式：以 # 开头的注释行，下一行为表达式。"""
    exprs = []
    with open(target_ic_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    alpha_idx = 0
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line:
            exprs.append({'alpha_idx': alpha_idx, 'expression': line})
            alpha_idx += 1
    return exprs


def load_expr_map(cache_dir: str, expr_list: list = None) -> dict:
    """加载 alpha_idx -> expression 映射。若传入 expr_list 则优先使用。"""
    if expr_list:
        return {e['alpha_idx']: e['expression'] for e in expr_list}
    expr_path = os.path.join(cache_dir, 'alpha_expressions.json')
    if os.path.exists(expr_path):
        with open(expr_path, 'r', encoding='utf-8') as f:
            exprs = json.load(f)
        return {e['alpha_idx']: e['expression'] for e in exprs}
    return {}


def compute_factor_correlation(df: pd.DataFrame, cols: list, method: str = 'daily') -> pd.DataFrame:
    """③ 按日算 Pearson 相关矩阵，method='daily' 时按日算后取平均。"""
    if not cols or len(cols) < 2:
        return pd.DataFrame(index=cols, columns=cols)
    if method == 'full':
        return df[cols].corr(method='pearson')
    # method == 'daily': 按日横截面
    daily_corrs = []
    for dt, g in df.groupby('dt'):  # 按日分组
        if len(g) < 2:  # 当日样本少于 2 个无法算相关，跳过
            continue
        sub = g[cols].dropna(how='all')
        if len(sub) < 2:
            continue
        c = sub.corr(method='pearson')
        if c is not None and not c.empty:  # 有效相关矩阵才加入
            daily_corrs.append(c)
    if not daily_corrs:
        return pd.DataFrame(index=cols, columns=cols)
    stacked = np.stack([d.reindex(cols, axis=0).reindex(cols, axis=1).values for d in daily_corrs])
    mean_corr = np.nanmean(stacked, axis=0)
    result = pd.DataFrame(mean_corr, index=cols, columns=cols)
    # 对角线补 1.0（自相关）
    for c in cols:
        if np.isnan(result.loc[c, c]):
            result.loc[c, c] = 1.0
    return result


def filter_by_correlation(corr: pd.DataFrame, ordered_cols: list, threshold: float) -> list:
    """④ 按 IC 排序后，与已保留因子相关超过阈值则剔除，返回保留的因子列表。"""
    if corr.empty or threshold >= 1.0:
        return ordered_cols
    kept = []
    for col in ordered_cols:  # 按 IC 排序后的因子顺序遍历
        ok = True
        for k in kept:  # 与已保留的因子逐一检查相关
            c = corr.loc[col, k]
            if np.isnan(c) or abs(c) > threshold:  # 相关超过阈值则剔除该因子
                ok = False
                break
        if ok:  # 与所有已保留因子相关均未超阈值，则保留
            kept.append(col)
    return kept


def main():
    parser = argparse.ArgumentParser(
        description='因子筛选：按 IC、ICIR、相关性筛选因子'
    )
    parser.add_argument('--data-csv', type=str, default=None,
                        help='原始行情 CSV 路径；指定则从数据计算 alpha（使用 pivot_table 面板形式），否则从 factor_cache 读取')
    parser.add_argument('--factors-file', type=str, default=None,
                        help='因子表达式文件，默认 target_ic.txt（# 注释 + 表达式）；从数据计算 alpha 时使用')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'因子缓存目录，默认 <项目根>/{FACTOR_CACHE_DIR}')
    parser.add_argument('--out-dir', type=str, default=None,
                        help='输出目录，默认 <项目根>/factor_cache')
    parser.add_argument('--output', type=str, default=None,
                        help='输出文件名，如 filtered_expressions.json')
    parser.add_argument('--min-ic', type=float, default=None,
                        help='最小 IC 阈值，低于此值的因子剔除')
    parser.add_argument('--min-icir', type=float, default=None,
                        help='最小 ICIR 阈值')
    parser.add_argument('--max-correlation', type=float, default=0.5,
                        help='最大允许因子间 Pearson 相关性，大于此值则剔除（默认 0.5）')
    parser.add_argument('--top-n', type=int, default=None,
                        help='仅保留前 N 个因子（按 --by 排序后，再按相关性去冗余）')
    parser.add_argument('--by', type=str, default='ic',
                        choices=['ic', 'icir', 'abs_ic'],
                        help='排序依据：ic / icir / abs_ic（默认按原始 IC 从大到小）')
    parser.add_argument('--sample', type=int, default=None,
                        help='抽样行数（加速 IC 计算），默认全量')
    parser.add_argument('--workers', type=int, default=16,
                        help='从数据计算 alpha 时的进程数，默认 4；设为 1 则串行')
    parser.add_argument('--correlation-method', type=str, default='full',
                        choices=['daily', 'full'],
                        help='相关性计算方式：full=全样本（默认），daily=按日横截面取平均')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    out_dir = args.out_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("因子筛选")
    print("=" * 60)

    # 1. 加载数据
    expr_list_used = None  # 从 target_ic 等加载的表达式列表，用于输出 expr_map
    if args.data_csv:
        # 从原始数据计算 alpha（使用 pivot_table 面板形式，与 factor_calculate 一致）
        print("\n[1/4] 从原始数据计算 alpha 因子值（pivot_table 面板形式）...")
        factors_file = args.factors_file or os.path.join(base_dir, 'target_ic.txt')
        if not os.path.exists(factors_file):
            raise FileNotFoundError(f"需因子表达式文件: {factors_file}")
        expr_list_used = load_expr_list_from_target_ic(factors_file)
        if not expr_list_used:
            raise ValueError(f"未从 {factors_file} 解析出任何表达式")
        df, alpha_cols = compute_alpha_from_data(
            args.data_csv, expr_list_used, args.sample, n_workers=args.workers
        )
        print(f"  数据: {args.data_csv}")
        print(f"  表达式: {factors_file} ({len(expr_list_used)} 个)")
        print(f"  计算模式: {'多进程' if args.workers > 1 else '串行'} ({args.workers} 进程)")
        print(f"  共 {len(df)} 行, {len(alpha_cols)} 个因子")
    else:
        # 从 factor_cache 读取已计算的因子值
        print("\n[1/4] 加载因子值...")
        df, alpha_cols = load_factor_data(cache_dir, args.sample)
        if 'future_return' not in df.columns:
            raise ValueError("factor_values 需包含 future_return 列")
        print(f"  共 {len(df)} 行, {len(alpha_cols)} 个因子")

    # 2. 计算各因子 IC/ICIR，并打印各年份 IC/ICIR
    print("\n[2/4] 计算各因子 IC/ICIR（含分年统计）...")
    metrics = []
    expr_map = load_expr_map(cache_dir, expr_list_used)
    for col in alpha_cols:
        ic, icir = compute_ic_icir(df, col)
        by_year = compute_ic_icir_by_year(df, col)
        expr = expr_map.get(int(col.split('_')[1]) if '_' in col else 0, '')
        print(f"\n  {col} (IC={ic:.4f}, ICIR={icir:.4f})")
        print(f"    表达式: {expr[:70]}{'...' if len(expr) > 70 else ''}")
        if by_year:
            print("    分年:")
            for y, v in sorted(by_year.items()):
                print(f"      {y}: IC={v[0]:.4f}, ICIR={v[1]:.4f}")
        metrics.append({
            'col': col,
            'alpha_idx': int(col.split('_')[1]) if '_' in col else 0,
            'ic': ic,
            'icir': icir,
            'abs_ic': abs(ic) if not np.isnan(ic) else 0,
        })
    metrics_df = pd.DataFrame(metrics)

    # 3. 筛选
    print("\n[3/4] 应用筛选条件...")
    keep_idx = np.ones(len(metrics_df), dtype=bool)
    if args.min_ic is not None:
        keep_idx &= (metrics_df['ic'] >= args.min_ic) | metrics_df['ic'].isna()
        print(f"  min_ic >= {args.min_ic}: 保留 {(keep_idx & ~metrics_df['ic'].isna()).sum()} 个")
    if args.min_icir is not None:
        keep_idx &= (metrics_df['icir'] >= args.min_icir) | metrics_df['icir'].isna()
        print(f"  min_icir >= {args.min_icir}: 保留 {(keep_idx & ~metrics_df['icir'].isna()).sum()} 个")
    metrics_df = metrics_df[keep_idx]

    # 排序：按原始 IC 从大到小（ascending=False）
    sort_col = args.by
    if sort_col == 'abs_ic':
        metrics_df = metrics_df.sort_values('abs_ic', ascending=False, na_position='last')
    else:
        metrics_df = metrics_df.sort_values(sort_col, ascending=False, na_position='last')

    if args.top_n is not None:
        metrics_df = metrics_df.head(args.top_n)
        print(f"  top_n={args.top_n}: 保留 {len(metrics_df)} 个")

    # 按 Pearson 相关性去冗余：按日横截面相关取平均，循环中剔除 > max_correlation 的因子
    if len(metrics_df) > 1:
        cols = metrics_df['col'].tolist()
        corr = compute_factor_correlation(df, cols, method=args.correlation_method)
        n_before = len(cols)
        kept_cols = filter_by_correlation(corr, cols, args.max_correlation)
        metrics_df = metrics_df[metrics_df['col'].isin(kept_cols)]
        meth = '按日横截面' if args.correlation_method == 'daily' else '全样本'
        print(f"  按 |IC| 排序后，剔除与已选因子 Pearson 相关({meth}) > {args.max_correlation} 的冗余因子: {n_before} -> {len(metrics_df)} 个")

    # 4. 输出
    print("\n[4/4] 保存结果...")
    # 保存 Pearson 相关性矩阵（按日横截面相关取平均）
    if len(alpha_cols) > 0:
        corr_full = compute_factor_correlation(df, alpha_cols, method=args.correlation_method)
        corr_path = os.path.join(out_dir, 'factor_pearson_correlation.csv')
        corr_full.to_csv(corr_path, encoding='utf-8-sig')
        print(f"  Pearson 相关性矩阵: {corr_path}")
    expr_map = load_expr_map(cache_dir, expr_list_used)
    filtered_exprs = []
    for _, row in metrics_df.iterrows():
        idx = row['alpha_idx']
        expr = expr_map.get(idx, '')
        filtered_exprs.append({'alpha_idx': idx, 'expression': expr})
        print(f"  {row['col']}: IC={row['ic']:.4f}, ICIR={row['icir']:.4f}  {expr[:50]}...")

    out_name = args.output or 'filtered_alpha_expressions.json'
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_exprs, f, ensure_ascii=False, indent=2)
    print(f"\n已保存: {out_path} ({len(filtered_exprs)} 个因子)")
    print("=" * 60)
    return 0


if __name__ == '__main__':
    exit(main())
