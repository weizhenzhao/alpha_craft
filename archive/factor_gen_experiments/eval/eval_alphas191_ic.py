#!/usr/bin/env python3
"""
加载 alphas/Alphas191/2026 路径下的 alpha 因子文件，
结合 csi800_jq_stock_daily.csv 计算每个因子在中证800上的 IC 均值和 ICIR，
按 IC 从高到低排序打印。

用法:
  python -m factor_gen.eval_alphas191_ic
  python -m factor_gen.eval_alphas191_ic --alpha-dir alphas/Alphas191/2026
  python -m factor_gen.eval_alphas191_ic --workers 8   # 8 进程并行（默认 CPU 核数）
  python -m factor_gen.eval_alphas191_ic --workers 1   # 串行
  python -m factor_gen.eval_alphas191_ic --no-neutralize  # 不做行业中性化

  python3 eval_alphas191_ic.py --alpha-dir alphas/Alphas191/2026 --workers 32
"""

import os
import re
import argparse
import warnings
import pandas as pd
import numpy as np
from multiprocessing import Pool

try:
    from factor_gen.industry_neutralize import add_industry_and_neutralize
    from factor_gen.stock_data import stock_data_path
except ImportError:
    from industry_neutralize import add_industry_and_neutralize
    from stock_data import stock_data_path

try:
    from factor_gen.factor_predict import load_unbuyable_stocks
except ImportError:
    from factor_predict import load_unbuyable_stocks

warnings.filterwarnings('ignore', message='.*correlation coefficient is not defined.*')
warnings.filterwarnings('ignore', message='.*DataFrameGroupBy.apply operated on the grouping columns.*', category=FutureWarning)

# 多进程 worker 用全局变量（由 initializer 初始化）
_stock_df = None
_stock_indexed = None  # 预建索引，加速 join
_base_dir = None
_neutralize = True
_unbuyable_map = None
_code_to_industry = None


# 1.4826 使 MAD 与正态分布标准差等价（σ ≈ 1.4826 × MAD）
MAD_SCALE = 1.4826


def _clip_alpha_by_mad(merged: pd.DataFrame, alpha_col: str = 'alpha', k: float = 3.0) -> pd.DataFrame:
    """使用 MAD（绝对中位数差）将 alpha 异常值裁剪到正常范围。
    MAD = median(|x - median(x)|)，按日横截面计算。向量化实现，避免 groupby.apply。"""
    if alpha_col not in merged.columns:
        return merged
    merged = merged.copy()
    merged['_med'] = merged.groupby('dt')[alpha_col].transform('median')
    merged['_dev'] = (merged[alpha_col].astype(float) - merged['_med']).abs()
    merged['_mad'] = merged.groupby('dt')['_dev'].transform('median')
    lower = merged['_med'] - k * MAD_SCALE * merged['_mad']
    upper = merged['_med'] + k * MAD_SCALE * merged['_mad']
    mask = merged['_mad'].notna() & (merged['_mad'] > 0)
    merged.loc[mask, alpha_col] = merged.loc[mask, alpha_col].clip(lower=lower[mask], upper=upper[mask])
    merged.drop(columns=['_med', '_dev', '_mad'], errors='ignore', inplace=True)
    return merged


def _filter_unbuyable(merged: pd.DataFrame, unbuyable_map: dict) -> pd.DataFrame:
    """排除当日涨停/停牌的股票（次日不可买），引用 factor_predict 的 load_unbuyable_stocks 结果"""
    if not unbuyable_map:
        return merged
    exclude_rows = []
    for dt, codes in unbuyable_map.items():
        for c in codes:
            exclude_rows.append({'_ex_dt': pd.Timestamp(dt).normalize(), '_ex_code': str(c)})
    if not exclude_rows:
        return merged
    exclude_df = pd.DataFrame(exclude_rows)
    merged = merged.copy()
    merged['_dt_norm'] = pd.to_datetime(merged['dt']).dt.normalize()
    merged = merged.merge(exclude_df, left_on=['_dt_norm', '代码'], right_on=['_ex_dt', '_ex_code'], how='left', indicator=True)
    merged = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge', '_dt_norm', '_ex_dt', '_ex_code'], errors='ignore')
    return merged


def _init_worker(stock_df, base_dir: str, neutralize: bool, unbuyable_map: dict = None, code_to_industry: dict = None):
    """每个 worker 进程启动时接收预加载数据，避免重复读盘"""
    global _stock_df, _stock_indexed, _base_dir, _neutralize, _unbuyable_map, _code_to_industry
    _stock_df = stock_df
    _stock_indexed = stock_df.set_index(['dt', '代码']) if stock_df is not None else None
    _base_dir = base_dir
    _neutralize = neutralize
    _unbuyable_map = unbuyable_map or {}
    _code_to_industry = code_to_industry or {}


def _eval_one_alpha(args):
    """评估单个 alpha 的 IC/ICIR（供多进程调用）"""
    alpha_path, alpha_name = args
    try:
        alpha_long = load_alpha_long(alpha_path)
        # 用 join 替代 merge，预索引的 stock 表查找更快
        merged = alpha_long.set_index(['dt', '代码']).join(_stock_indexed, how='inner').reset_index()
        merged = _filter_unbuyable(merged, _unbuyable_map)
        merged = _clip_alpha_by_mad(merged, alpha_col='alpha')
        if _neutralize and _base_dir:
            merged = add_industry_and_neutralize(merged, 'alpha', _base_dir, mcap_col='总市值(万元)' if '总市值(万元)' in merged.columns else None, code_to_industry=_code_to_industry)
            merged = merged.drop(columns=['alpha']).rename(columns={'alpha_neutral': 'alpha'})
            merged = merged[['dt', '代码', 'alpha', 'future_return']]
        mean_ic, icir = compute_ic_icir(merged, exclude_last_day=True)
        quantile_stats = compute_quantile_ic_icir(merged, n_quantiles=10, exclude_last_day=True)
        print(f"  {alpha_name} 计算完毕", flush=True)
        return {'alpha': alpha_name, 'ic': mean_ic, 'icir': icir, 'quantile_stats': quantile_stats}
    except Exception as e:
        print(f"  {alpha_name} 计算失败: {e}", flush=True)
        return {'alpha': alpha_name, 'ic': np.nan, 'icir': np.nan, 'quantile_stats': {}, 'error': str(e)}


def load_stock_data(csv_path: str) -> pd.DataFrame:
    """加载股票数据并计算次日收益率 future_return，含 总市值(万元)（若有）用于市值中性化"""
    df = pd.read_csv(csv_path, encoding='utf-8-sig', low_memory=False)
    date_col = 'dt' if 'dt' in df.columns else ('时间' if '时间' in df.columns else None)
    if date_col is None:
        raise ValueError("CSV 需包含 dt 或 时间 列")
    cols = ['代码', date_col, '收盘价(元)']
    if '总市值(万元)' in df.columns:
        cols.append('总市值(万元)')
    df = df[cols].copy()
    df = df.rename(columns={date_col: 'dt'})
    df['dt'] = pd.to_datetime(df['dt'].astype(str).str[:10])
    df['收盘价(元)'] = pd.to_numeric(df['收盘价(元)'], errors='coerce')
    df = df.sort_values(['代码', 'dt'])
    df['future_return'] = df.groupby('代码')['收盘价(元)'].pct_change().shift(-1)
    out_cols = ['dt', '代码', 'future_return']
    if '总市值(万元)' in df.columns:
        df['总市值(万元)'] = pd.to_numeric(df['总市值(万元)'], errors='coerce').fillna(0)
        out_cols.append('总市值(万元)')
    return df[out_cols].dropna(subset=['future_return'])


def load_alpha_long(alpha_path: str) -> pd.DataFrame:
    """加载单个 alpha 文件，转为长表 (dt, 代码, alpha)"""
    df = pd.read_csv(alpha_path, index_col=0)
    df.index = pd.to_datetime(df.index)
    long_df = df.stack().reset_index()
    long_df.columns = ['dt', '代码', 'alpha']
    long_df['dt'] = pd.to_datetime(long_df['dt'])
    long_df = long_df.dropna(subset=['alpha'])
    return long_df


def compute_ic_icir(eval_df: pd.DataFrame, exclude_last_day: bool = True) -> tuple:
    """
    从 eval_df(dt, 代码, alpha, future_return) 计算日均 IC 与 ICIR。
    exclude_last_day: 若最后一天 future_return 为 NaN 或数据不完整，不计入 IC 均值。
    """
    eval_df = eval_df.dropna(how='any')
    if len(eval_df) < 2:
        return np.nan, np.nan
    if exclude_last_day:
        last_date = eval_df['dt'].max()
        eval_df = eval_df[eval_df['dt'] != last_date]
    daily_ics = []
    for dt, g in eval_df.groupby('dt'):
        if len(g) < 2:
            continue
        ic = g['alpha'].corr(g['future_return'], method='spearman')
        if not (np.isnan(ic) or np.isinf(ic)):
            daily_ics.append(ic)
    if not daily_ics:
        return np.nan, np.nan
    mean_ic = float(np.mean(daily_ics))
    std_ic = float(np.std(daily_ics, ddof=1)) if len(daily_ics) > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 0 else (0.0 if daily_ics else np.nan)
    return mean_ic, icir


def compute_quantile_ic_icir(eval_df: pd.DataFrame, n_quantiles: int = 10, exclude_last_day: bool = True) -> dict:
    """
    将因子值按日横截面划分为 n_quantiles 分位，计算每个分位的 IC（日均收益均值）和 ICIR（收益均值/标准差）。
    返回 {quantile: {'ic': float, 'icir': float}, ...} 及 max_ic_quantile, max_icir_quantile。
    """
    eval_df = eval_df.dropna(how='any')
    if len(eval_df) < 2:
        return {}
    if exclude_last_day:
        last_date = eval_df['dt'].max()
        eval_df = eval_df[eval_df['dt'] != last_date]
    # 按日横截面计算分位（分位1=因子值最高，分位10=因子值最低，从高到低）
    eval_df = eval_df.copy()
    eval_df['quantile'] = eval_df.groupby('dt')['alpha'].transform(
        lambda x: pd.qcut(x.rank(method='first', ascending=False), n_quantiles, labels=False, duplicates='drop') + 1
    )
    # 处理 qcut 可能产生的 NaN（如某日样本不足）
    eval_df = eval_df.dropna(subset=['quantile'])
    eval_df['quantile'] = eval_df['quantile'].astype(int)
    # 每个分位每个交易日的平均 future_return
    daily_ret = eval_df.groupby(['dt', 'quantile'])['future_return'].mean().reset_index()
    # 每个分位的时间序列收益
    quantile_stats = {}
    for q in range(1, n_quantiles + 1):
        q_ret = daily_ret[daily_ret['quantile'] == q]['future_return'].values
        if len(q_ret) < 2:
            quantile_stats[q] = {'ic': np.nan, 'icir': np.nan}
            continue
        mean_ret = float(np.mean(q_ret))
        std_ret = float(np.std(q_ret, ddof=1))
        icir = (mean_ret / std_ret) if std_ret > 0 else (0.0 if len(q_ret) else np.nan)
        quantile_stats[q] = {'ic': mean_ret, 'icir': icir}
    return quantile_stats


def filter_by_correlation(corr: pd.DataFrame, ordered_cols: list, threshold: float) -> list:
    """
    按 ordered_cols 顺序依次加入，若与已选集合中任一项 |相关性| > threshold 则剔除。
    贪心：优先保留排序靠前的因子，剔除与已选因子相关性过高的冗余因子。
    """
    if corr.empty or threshold >= 1.0:
        return ordered_cols
    arr = corr.reindex(index=ordered_cols, columns=ordered_cols).to_numpy()
    kept_idx = []
    kept_names = []
    for i, col in enumerate(ordered_cols):
        if kept_idx:
            vals = arr[i, np.asarray(kept_idx)]
            if np.any(np.isnan(vals)) or np.any(np.abs(vals) > threshold):
                continue
        kept_idx.append(i)
        kept_names.append(col)
    return kept_names


def main():
    parser = argparse.ArgumentParser(description='评估 Alphas191 因子 IC/ICIR')
    parser.add_argument('--alpha-dir', type=str, default='alphas/Alphas191/2026',
                        help='alpha 因子文件目录')
    parser.add_argument('--data-csv', type=str, default=None,
                        help='股票 panel（默认 jq csi800_jq_stock_daily.csv）')
    parser.add_argument('--limit', type=int, default=None,
                        help='仅评估前 N 个因子（用于快速测试）')
    parser.add_argument('--workers', type=int, default=None,
                        help='并行进程数，默认 CPU 核数；设为 1 则串行')
    parser.add_argument('--no-neutralize', action='store_true',
                        help='不做行业中性化（默认做行业中性化）')
    args = parser.parse_args()

    # 项目根目录（factor_gen 的上级）
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    alpha_dir = os.path.join(base_dir, args.alpha_dir)
    data_csv = os.path.join(base_dir, args.data_csv) if args.data_csv else stock_data_path(base_dir)

    if not os.path.isdir(alpha_dir):
        print(f"错误: 目录不存在 {alpha_dir}")
        return
    if not os.path.exists(data_csv):
        print(f"错误: 数据文件不存在 {data_csv}")
        return

    neutralize = not args.no_neutralize
    print("=" * 70)
    print("Alphas191 因子 IC/ICIR 评估（中证800）")
    print("=" * 70)
    print(f"Alpha 目录: {alpha_dir}")
    print(f"股票数据: {data_csv}")
    print(f"行业中性化、市值对数中性化: {'是' if neutralize else '否'}")
    print(f"MAD 异常值修正: 是（按日横截面，中位数±3×1.4826×MAD）")

    # 1. 加载股票数据与 future_return
    print("\n[1/4] 加载股票数据...")
    stock_df = load_stock_data(data_csv)
    print(f"  有效记录: {len(stock_df)} 条")

    # 加载不可买入股票（当日涨停/停牌，次日不可买）
    dates = sorted(stock_df['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates)
    if unbuyable_map:
        n_excl = sum(len(s) for s in unbuyable_map.values())
        print(f"  已加载涨停/停牌过滤: {len(unbuyable_map)} 天共 {n_excl} 条不可买入记录")

    # 预加载行业映射（industry + 历史成分，多进程时避免重复读）
    code_to_industry = {}
    if neutralize:
        try:
            from factor_gen.industry_neutralize import load_industry_from_industry_sw_all
        except ImportError:
            from industry_neutralize import load_industry_from_industry_sw_all
        industry_dir = os.path.join(base_dir, 'industry_sw_all')
        code_to_industry = load_industry_from_industry_sw_all(industry_dir)
        print(f"  已预加载行业映射（industry + 历史成分）: {len(code_to_industry)} 只股票")

    # 2. 加载所有 alpha 文件并计算 IC/ICIR
    print("\n[2/4] 加载 alpha 因子并计算 IC/ICIR...")
    alpha_files = sorted([f for f in os.listdir(alpha_dir) if re.match(r'alpha\d+\.csv$', f)],
                         key=lambda x: int(re.search(r'alpha(\d+)', x).group(1)))
    if args.limit:
        alpha_files = alpha_files[:args.limit]
        print(f"  仅评估前 {args.limit} 个因子")
    tasks = [(os.path.join(alpha_dir, f), f.replace('.csv', '')) for f in alpha_files]
    n_workers = args.workers if args.workers is not None else (os.cpu_count() or 4)
    print(f"  {'串行' if n_workers <= 1 else f'{n_workers} 进程并行'}")

    if n_workers <= 1:
        stock_indexed = stock_df.set_index(['dt', '代码'])
        results = []
        for alpha_path, alpha_name in tasks:
            try:
                alpha_long = load_alpha_long(alpha_path)
                merged = alpha_long.set_index(['dt', '代码']).join(stock_indexed, how='inner').reset_index()
                merged = _filter_unbuyable(merged, unbuyable_map)
                merged = _clip_alpha_by_mad(merged, alpha_col='alpha')
                if neutralize:
                    merged = add_industry_and_neutralize(merged, 'alpha', base_dir, mcap_col='总市值(万元)' if '总市值(万元)' in merged.columns else None, code_to_industry=code_to_industry)
                    merged = merged.drop(columns=['alpha']).rename(columns={'alpha_neutral': 'alpha'})
                    merged = merged[['dt', '代码', 'alpha', 'future_return']]
                mean_ic, icir = compute_ic_icir(merged, exclude_last_day=True)
                quantile_stats = compute_quantile_ic_icir(merged, n_quantiles=10, exclude_last_day=True)
                results.append({'alpha': alpha_name, 'ic': mean_ic, 'icir': icir, 'quantile_stats': quantile_stats})
                print(f"  {alpha_name} 计算完毕")
            except Exception as e:
                results.append({'alpha': alpha_name, 'ic': np.nan, 'icir': np.nan, 'quantile_stats': {}})
                print(f"  {alpha_name} 计算失败: {e}")
    else:
        initargs = (stock_df, base_dir, neutralize, unbuyable_map, code_to_industry)
        chunksize = max(1, len(tasks) // (n_workers * 4))  # 减少进程间通信
        with Pool(processes=n_workers, initializer=_init_worker, initargs=initargs) as pool:
            raw_results = pool.map(_eval_one_alpha, tasks, chunksize=chunksize)
        results = []
        for r in raw_results:
            r.pop('error', None)  # 移除 error 键，worker 已打印
            results.append(r)

    # 3. 按 IC 从高到低排序并打印
    print("\n[3/5] 按 IC 从高到低排序结果")
    print("=" * 70)
    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values('ic', ascending=False, na_position='last')
    print(f"{'排名':<6} {'因子':<12} {'IC均值':<12} {'ICIR':<12}")
    print("-" * 70)
    for rank, (_, row) in enumerate(df_res.iterrows(), 1):
        ic_str = f"{row['ic']:.6f}" if not np.isnan(row['ic']) else "N/A"
        icir_str = f"{row['icir']:.6f}" if not np.isnan(row['icir']) else "N/A"
        print(f"{rank:<6} {row['alpha']:<12} {ic_str:<12} {icir_str:<12}")
    print("=" * 70)
    valid = df_res['ic'].notna()
    if valid.any():
        print(f"\n有效因子数: {valid.sum()}")
        print(f"IC 最高: {df_res.loc[valid, 'ic'].max():.6f} ({df_res.loc[valid, 'alpha'].iloc[0]})")
        print(f"IC 最低: {df_res.loc[valid, 'ic'].min():.6f}")

    # 3.5 各因子 10 分位 IC/ICIR 分析（在计算相关系数之前），输出到文件
    quantile_out_path = os.path.join(alpha_dir, 'quantile_ic_icir.txt')
    lines = []
    lines.append("各因子 10 分位 IC/ICIR 分析")
    lines.append("=" * 70)
    for _, row in df_res.iterrows():
        alpha_name = row['alpha']
        qs = row.get('quantile_stats', {})
        if not qs:
            lines.append(f"\n  {alpha_name}: 无分位数据")
            continue
        ics = [qs.get(q, {}).get('ic', np.nan) for q in range(1, 11)]
        icirs = [qs.get(q, {}).get('icir', np.nan) for q in range(1, 11)]
        arr_ic = np.array(ics, dtype=float)
        arr_icir = np.array(icirs, dtype=float)
        max_ic_q = int(np.nanargmax(arr_ic) + 1) if np.any(np.isfinite(arr_ic)) else None
        max_icir_q = int(np.nanargmax(arr_icir) + 1) if np.any(np.isfinite(arr_icir)) else None
        lines.append(f"\n  {alpha_name}:")
        lines.append(f"    {'分位':<6} {'IC':<12} {'ICIR':<12}")
        for q in range(1, 11):
            ic_val = qs.get(q, {}).get('ic', np.nan)
            icir_val = qs.get(q, {}).get('icir', np.nan)
            ic_s = f"{ic_val:.6f}" if np.isfinite(ic_val) else "N/A"
            icir_s = f"{icir_val:.6f}" if np.isfinite(icir_val) else "N/A"
            mark = ""
            if max_ic_q == q:
                mark = " [IC最大]"
            elif max_icir_q == q:
                mark = " [ICIR最大]"
            elif max_ic_q == max_icir_q == q:
                mark = " [IC最大,ICIR最大]"
            lines.append(f"    {q:<6} {ic_s:<12} {icir_s:<12}{mark}")
        if max_ic_q:
            lines.append(f"    -> IC 最大分位: 第{max_ic_q}分位")
        if max_icir_q and max_icir_q != max_ic_q:
            lines.append(f"    -> ICIR 最大分位: 第{max_icir_q}分位")
    lines.append("\n" + "=" * 70)
    with open(quantile_out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"\n[3.5/5] 各因子 10 分位 IC/ICIR 分析已保存至: {quantile_out_path}")

    # 4. 对 |IC|>0.01 或 |ICIR|>0.2 的因子计算皮尔逊相关性
    high_ic = df_res[
        (df_res['ic'].notna() & (df_res['ic'].abs() > 0.01)) |
        (df_res['icir'].notna() & (df_res['icir'].abs() > 0.2))
    ]
    if len(high_ic) >= 2:
        print("\n[4/5] |IC|>0.01 或 |ICIR|>0.2 因子皮尔逊相关性...")
        alphas_high = high_ic['alpha'].tolist()
        print(f"  共 {len(alphas_high)} 个因子: {', '.join(alphas_high)}")
        # 加载因子数据并合并为宽表 (dt, 代码) x 因子
        merged_wide = None
        for a in alphas_high:
            path = os.path.join(alpha_dir, f"{a}.csv")
            long_df = load_alpha_long(path)
            long_df = long_df.rename(columns={'alpha': a})
            if merged_wide is None:
                merged_wide = long_df
            else:
                merged_wide = merged_wide.merge(long_df[[a, 'dt', '代码']], on=['dt', '代码'], how='inner')
        if merged_wide is not None and len(merged_wide) > 0:
            for a in alphas_high:
                merged_wide = _clip_alpha_by_mad(merged_wide, alpha_col=a)
            corr_mat = merged_wide[alphas_high].corr(method='pearson')
            corr_path = os.path.join(alpha_dir, 'ic_high_pearson_corr.csv')
            corr_mat.round(6).to_csv(corr_path)
            print(f"\n  已保存至: {corr_path}")
            # 剔除与已选因子相关性 > 0.7 的冗余因子
            kept = filter_by_correlation(corr_mat, alphas_high, threshold=0.7)
            removed = [a for a in alphas_high if a not in kept]
            print(f"\n  剔除相关性>0.7的冗余因子: {len(removed)} 个 -> {removed}")
            print(f"  保留因子 ({len(kept)} 个): {', '.join(kept)}")
            # 保存保留因子的相关性矩阵
            if len(kept) >= 2:
                corr_kept = corr_mat.loc[kept, kept]
                corr_kept_path = os.path.join(alpha_dir, 'ic_high_pearson_corr_kept.csv')
                corr_kept.round(6).to_csv(corr_kept_path)
                print(f"  保留因子相关性矩阵已保存至: {corr_kept_path}")
    elif len(high_ic) == 1:
        print(f"\n[4/5] 满足筛选条件的仅 1 个因子 ({high_ic['alpha'].iloc[0]})，跳过相关性计算")
    else:
        print("\n[4/5] 无满足筛选条件的因子（|IC|>0.01 或 |ICIR|>0.2），跳过相关性计算")


if __name__ == '__main__':
    main()
