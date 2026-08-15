#!/usr/bin/env python3
"""
计算因子之间的相关系数矩阵，并输出因子与表达式的映射。
从 factor_cache/factor_values.parquet 或 factor_values.csv 读取因子值，计算 Pearson 相关系数，保存到 data/ 目录。

用法:
  python -m factor_gen.factor_correlation
  python -m factor_gen.factor_correlation --cache-dir 路径 --out-dir 路径
  python -m factor_gen.factor_correlation --sample 50000   # 抽样加速（默认全量）
"""

import os
import json
import argparse
import pandas as pd
import numpy as np

FACTOR_CACHE_DIR = 'factor_cache'


def load_alpha_columns(cache_dir: str) -> list:
    """从 scaling_params 或 factor_values 获取 alpha 列名"""
    scale_path = os.path.join(cache_dir, 'scaling_params.csv')
    if os.path.exists(scale_path):
        df = pd.read_csv(scale_path, encoding='utf-8-sig')
        return df['column'].tolist()
    # 备选：从 alpha_expressions 推断
    expr_path = os.path.join(cache_dir, 'alpha_expressions.json')
    if os.path.exists(expr_path):
        with open(expr_path, 'r', encoding='utf-8') as f:
            exprs = json.load(f)
        return [f"alpha_{e['alpha_idx']}" for e in exprs]
    return []


def load_expr_map(cache_dir: str) -> dict:
    """加载 alpha_idx -> expression 映射"""
    expr_path = os.path.join(cache_dir, 'alpha_expressions.json')
    if os.path.exists(expr_path):
        with open(expr_path, 'r', encoding='utf-8') as f:
            exprs = json.load(f)
        return {e['alpha_idx']: e['expression'] for e in exprs}
    weights_path = os.path.join(cache_dir, 'linear_alpha_weights.csv')
    if os.path.exists(weights_path):
        df = pd.read_csv(weights_path, encoding='utf-8-sig')
        return dict(zip(df['alpha_idx'], df['expression']))
    return {}


def main():
    parser = argparse.ArgumentParser(
        description='计算因子相关系数矩阵'
    )
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'因子缓存目录，默认 <项目根>/{FACTOR_CACHE_DIR}')
    parser.add_argument('--out-dir', type=str, default=None,
                        help='输出目录，默认 <项目根>/data')
    parser.add_argument('--sample', type=int, default=None,
                        help='抽样行数（加速），默认全量')
    parser.add_argument('--method', type=str, default='pearson',
                        choices=['pearson', 'spearman'],
                        help='相关系数方法，默认 pearson')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    out_dir = args.out_dir or os.path.join(base_dir, 'data')

    print("=" * 60)
    print("因子相关系数矩阵计算")
    print("=" * 60)

    # 1. 获取 alpha 列
    alpha_cols = load_alpha_columns(cache_dir)
    if not alpha_cols:
        raise FileNotFoundError(f"无法获取 alpha 列，请检查 {cache_dir}")
    print(f"\n[1/4] 因子列: {len(alpha_cols)} 个")

    # 2. 加载因子值（仅 alpha 列）
    try:
        from factor_gen.factor_predict import _get_factor_values_path
    except ImportError:
        from factor_predict import _get_factor_values_path
    factor_path, fmt = _get_factor_values_path(cache_dir)
    if not os.path.exists(factor_path):
        raise FileNotFoundError(f"因子值文件不存在: {factor_path}")
    print(f"\n[2/4] 加载因子值 ({fmt})...")
    usecols = ['dt', '代码'] + [c for c in alpha_cols if c != 'dt' and c != '代码']
    if fmt == 'parquet':
        try:
            import pyarrow.parquet as pq
            header = pq.ParquetFile(factor_path).schema.names
        except Exception:
            header = pd.read_parquet(factor_path).columns.tolist()
    else:
        header = pd.read_csv(factor_path, nrows=0).columns.tolist()
    usecols = [c for c in usecols if c in header]
    if not usecols:
        usecols = [c for c in header if c.startswith('alpha_')]
    if not usecols:
        raise ValueError("factor_values 中未找到 alpha 列")

    if fmt == 'parquet':
        df = pd.read_parquet(factor_path, columns=usecols)
        if args.sample:
            df = df.head(args.sample)
            print(f"  抽样 {args.sample} 行")
        else:
            print(f"  共 {len(df)} 行")
    else:
        if args.sample:
            df = pd.read_csv(factor_path, encoding='utf-8-sig', usecols=usecols, nrows=args.sample)
            print(f"  抽样 {args.sample} 行")
        else:
            df = pd.read_csv(factor_path, encoding='utf-8-sig', usecols=usecols)
            print(f"  共 {len(df)} 行")
    df = df.replace([np.inf, -np.inf], np.nan)
    alpha_only = [c for c in usecols if c.startswith('alpha_')]
    if not alpha_only:
        alpha_only = usecols

    # 3. 计算相关系数矩阵
    print(f"\n[3/4] 计算 {args.method} 相关系数...")
    corr = df[alpha_only].corr(method=args.method)
    # 重命名为 f0, f1, ...
    idx_map = {c: f"f{int(c.split('_')[1])}" for c in alpha_only}
    corr = corr.rename(index=idx_map, columns=idx_map)

    # 4. 保存
    print(f"\n[4/4] 保存结果...")
    os.makedirs(out_dir, exist_ok=True)
    matrix_path = os.path.join(out_dir, 'factor_correlation_matrix.csv')
    corr.to_csv(matrix_path, encoding='utf-8-sig')
    print(f"  相关系数矩阵: {matrix_path}")

    expr_map = load_expr_map(cache_dir)
    map_path = os.path.join(out_dir, 'factor_correlation_expr_map.txt')
    with open(map_path, 'w', encoding='utf-8') as f:
        for i in sorted(idx_map.values(), key=lambda x: int(x[1:])):
            expr = expr_map.get(int(i[1:]), '')
            f.write(f"{i}: {expr}\n")
    print(f"  因子表达式映射: {map_path}")

    print("\n" + "=" * 60)
    print("完成")
    print("=" * 60)
    return corr


if __name__ == '__main__':
    main()
