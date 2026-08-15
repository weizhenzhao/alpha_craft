#!/usr/bin/env python3
"""
加载 alphas/Alphas191/2026 路径下的 alpha 因子文件，
结合 csi800_jq_stock_daily.csv 计算每个因子在中证800上的 IC 均值和 ICIR，
按 IC 从高到低排序打印。

与 eval_alphas191_ic 的区别：计算 IC/ICIR 时使用「指数残差收益」替代原始 future_return。
每股 b0、b1 在训练窗内对指数次日收益 OLS 估计（与 factor_train_raw 一致），
默认从 factor_cache_news/index_residualize_betas.csv 读取；也可用 --recompute-betas 现场估计。

用法:
  python -m factor_gen.eval_alphas191_ic_residual
  python -m factor_gen.eval_alphas191_ic_residual --workers 32
  python -m factor_gen.eval_alphas191_ic_residual --cache-dir factor_cache_news
  python -m factor_gen.eval_alphas191_ic_residual --recompute-betas --train-before 2025-01-01
  python -m factor_gen.eval_alphas191_ic_residual --no-neutralize
"""

import os
import re
import argparse
import warnings
import pandas as pd
import numpy as np
from multiprocessing import Pool

try:
    from factor_gen.eval_alphas191_ic import (
        MAD_SCALE,
        _clip_alpha_by_mad,
        _filter_unbuyable,
        _init_worker,
        _eval_one_alpha,
        load_alpha_long,
        compute_ic_icir,
        compute_quantile_ic_icir,
        filter_by_correlation,
    )
    from factor_gen.factor_predict import load_unbuyable_stocks
    from factor_gen.factor_train_raw import (
        index_excel_path,
        index_future_return_by_dt,
        residualize_future_return_against_index,
    )
    from factor_gen.factor_calculate import load_and_prepare_data, compute_future_return
    from factor_gen.industry_neutralize import add_industry_and_neutralize
    from factor_gen.stock_data import stock_data_path
except ImportError:
    from eval_alphas191_ic import (
        MAD_SCALE,
        _clip_alpha_by_mad,
        _filter_unbuyable,
        _init_worker,
        _eval_one_alpha,
        load_alpha_long,
        compute_ic_icir,
        compute_quantile_ic_icir,
        filter_by_correlation,
    )
    from factor_predict import load_unbuyable_stocks
    from factor_train_raw import (
        index_excel_path,
        index_future_return_by_dt,
        residualize_future_return_against_index,
    )
    from factor_calculate import load_and_prepare_data, compute_future_return
    from industry_neutralize import add_industry_and_neutralize
    from stock_data import stock_data_path

warnings.filterwarnings('ignore', message='.*correlation coefficient is not defined.*')
warnings.filterwarnings('ignore', message='.*DataFrameGroupBy.apply operated on the grouping columns.*', category=FutureWarning)


def _betas_csv_path(base_dir: str, cache_dir: str | None, betas_csv: str | None) -> str | None:
    if betas_csv:
        p = betas_csv if os.path.isabs(betas_csv) else os.path.join(base_dir, betas_csv)
        return p
    if cache_dir:
        return os.path.join(base_dir, cache_dir, 'index_residualize_betas.csv')
    return None


def apply_residual_from_saved_betas(
    stock_df: pd.DataFrame,
    base_dir: str,
    betas_path: str,
    *,
    index_excel: str | None = None,
) -> pd.DataFrame:
    """用已保存的每股 b0、b1 将 future_return 替换为对指数次日收益的残差。"""
    path = index_excel or index_excel_path(base_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(f"指数 Excel 不存在: {path}")
    if not os.path.exists(betas_path):
        raise FileNotFoundError(f"beta 文件不存在: {betas_path}")

    idx_fwd = index_future_return_by_dt(path)
    betas = pd.read_csv(betas_path, encoding='utf-8-sig')
    if '代码' not in betas.columns or 'b0' not in betas.columns or 'b1' not in betas.columns:
        raise ValueError(f"beta 文件需含 代码,b0,b1 列: {betas_path}")
    betas['代码'] = betas['代码'].astype(str)
    bmap = betas.set_index('代码')

    out = stock_df.copy()
    out['future_return_raw'] = out['future_return']
    dt_norm = pd.to_datetime(out['dt']).dt.normalize()
    out['_index_ret'] = dt_norm.map(idx_fwd)
    codes = out['代码'].astype(str)
    b0 = codes.map(bmap['b0']).fillna(0.0).astype(float).values
    b1 = codes.map(bmap['b1']).fillna(0.0).astype(float).values
    y = out['future_return'].astype(float).values
    pred = b0 + b1 * out['_index_ret'].astype(float).values
    out['future_return'] = y - pred
    out.drop(columns=['_index_ret'], inplace=True)
    return out


def load_stock_data_for_residual(csv_path: str) -> pd.DataFrame:
    """
    加载股票数据并计算次日收益（与训练管线一致：compute_future_return）。
    含 总市值(万元) 用于市值中性化。
    """
    df = load_and_prepare_data(csv_path)
    df = df.sort_values(['代码', 'dt'])
    df['future_return'] = compute_future_return(df)
    out_cols = ['dt', '代码', 'future_return']
    if '总市值(万元)' in df.columns:
        df['总市值(万元)'] = pd.to_numeric(df['总市值(万元)'], errors='coerce').fillna(0)
        out_cols.append('总市值(万元)')
    return df[out_cols].dropna(subset=['future_return'])


def build_train_mask(
    stock_df: pd.DataFrame,
    train_before: str,
    train_years: str | None,
) -> pd.Series:
    dt = pd.to_datetime(stock_df['dt'])
    before = pd.Timestamp(train_before)
    mask = dt < before
    if train_years:
        parts = [p.strip() for p in str(train_years).split(',') if p.strip()]
        years = set()
        for p in parts:
            if '-' in p:
                a, b = p.split('-', 1)
                years.update(range(int(a), int(b) + 1))
            else:
                years.add(int(p))
        mask = mask & dt.dt.year.isin(years)
    return mask


def residualize_stock_returns(
    stock_df: pd.DataFrame,
    base_dir: str,
    data_csv: str,
    *,
    betas_path: str | None,
    recompute_betas: bool,
    train_before: str,
    train_years: str | None,
    index_excel: str | None,
    min_train_obs: int,
) -> tuple[pd.DataFrame, dict]:
    """将 stock_df 的 future_return 替换为指数残差收益，返回元信息。"""
    meta: dict = {'mode': 'per_stock_vector'}

    if recompute_betas or not betas_path or not os.path.exists(betas_path):
        train_mask = build_train_mask(stock_df, train_before, train_years)
        n_train = int(train_mask.sum())
        print(f"  现场估计每股 beta（训练样本行数: {n_train}，train_before={train_before}"
              + (f"，train_years={train_years}" if train_years else "") + "）")
        out, meta = residualize_future_return_against_index(
            stock_df,
            base_dir,
            train_mask,
            min_obs_per_stock=min_train_obs,
            excel_path=index_excel,
            data_csv=data_csv,
        )
        meta['betas_source'] = 'recomputed'
        meta['n_train_rows'] = n_train
        betas_df = meta.get('betas_df')
        if betas_df is not None and not betas_df.empty:
            n_fit = int((betas_df['n_train_obs'] >= min_train_obs).sum())
            n_zero = int((betas_df['n_train_obs'] < min_train_obs).sum())
            print(f"  估计完成: 有效 beta {n_fit} 只，样本不足置零 {n_zero} 只")
        return out, meta

    print(f"  使用已保存 beta: {betas_path}")
    out = apply_residual_from_saved_betas(
        stock_df, base_dir, betas_path, index_excel=index_excel
    )
    betas = pd.read_csv(betas_path, encoding='utf-8-sig')
    n_fit = int((betas.get('n_train_obs', 999) >= min_train_obs).sum()) if 'n_train_obs' in betas.columns else len(betas)
    meta['betas_source'] = betas_path
    meta['n_stocks_in_betas'] = len(betas)
    meta['n_fitted_stocks'] = n_fit
    print(f"  beta 表股票数: {len(betas)}，训练期有效估计: {n_fit}")
    return out, meta


def main():
    parser = argparse.ArgumentParser(description='评估 Alphas191 因子 IC/ICIR（指数残差收益）')
    parser.add_argument('--alpha-dir', type=str, default='alphas/Alphas191/2026',
                        help='alpha 因子文件目录')
    parser.add_argument('--data-csv', type=str, default=None,
                        help='股票 panel（默认 jq csi800_jq_stock_daily.csv）')
    parser.add_argument('--cache-dir', type=str, default='factor_cache_news',
                        help='含 index_residualize_betas.csv 的目录（默认 factor_cache_news）')
    parser.add_argument('--betas-csv', type=str, default=None,
                        help='每股 b0/b1 CSV；未指定则用 cache-dir/index_residualize_betas.csv')
    parser.add_argument('--recompute-betas', action='store_true',
                        help='不用缓存 beta，在训练窗内重新 OLS 估计')
    parser.add_argument('--train-before', type=str, default='2025-01-01',
                        help='--recompute-betas 时训练集截止日期（不含）')
    parser.add_argument('--train-years', type=str, default=None,
                        help='--recompute-betas 时限定训练年份，如 2020-2024')
    parser.add_argument('--index-excel', type=str, default=None,
                        help='指数日频数据（默认 jq csi800_jq_index_daily.csv）')
    parser.add_argument('--min-train-obs', type=int, default=2,
                        help='每股最少训练样本数，不足则 b0=b1=0')
    parser.add_argument('--limit', type=int, default=None,
                        help='仅评估前 N 个因子（用于快速测试）')
    parser.add_argument('--workers', type=int, default=None,
                        help='并行进程数，默认 CPU 核数；设为 1 则串行')
    parser.add_argument('--no-neutralize', action='store_true',
                        help='不做行业中性化（默认做行业中性化）')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    alpha_dir = os.path.join(base_dir, args.alpha_dir)
    data_csv = os.path.join(base_dir, args.data_csv) if args.data_csv else stock_data_path(base_dir)
    index_excel = (
        os.path.join(base_dir, args.index_excel) if args.index_excel else None
    )
    betas_path = _betas_csv_path(base_dir, args.cache_dir, args.betas_csv)

    if not os.path.isdir(alpha_dir):
        print(f"错误: 目录不存在 {alpha_dir}")
        return
    if not os.path.exists(data_csv):
        print(f"错误: 数据文件不存在 {data_csv}")
        return

    neutralize = not args.no_neutralize
    print("=" * 70)
    print("Alphas191 因子 IC/ICIR 评估（中证800，指数残差收益）")
    print("=" * 70)
    print(f"Alpha 目录: {alpha_dir}")
    print(f"股票数据: {data_csv}")
    print(f"收益标签: 指数残差 future_return（每股 b0 + b1×指数次日收益）")
    if args.recompute_betas:
        print(f"Beta 来源: 现场估计（train_before={args.train_before}）")
    elif betas_path and os.path.exists(betas_path):
        print(f"Beta 来源: {betas_path}")
    else:
        print(f"Beta 来源: 现场估计（未找到 {betas_path}）")
    print(f"指数数据: {index_excel or index_excel_path(base_dir)}")
    print(f"次日收益计算: compute_future_return（与 factor_train 一致）")
    print(f"行业中性化、市值对数中性化: {'是' if neutralize else '否'}")
    print(f"MAD 异常值修正: 是（按日横截面，中位数±3×{MAD_SCALE}×MAD）")

    print("\n[1/4] 加载股票数据...")
    stock_df = load_stock_data_for_residual(data_csv)
    print(f"  有效记录: {len(stock_df)} 条")

    print("\n[1.5/4] 指数残差化 future_return...")
    try:
        stock_df, resid_meta = residualize_stock_returns(
            stock_df,
            base_dir,
            data_csv,
            betas_path=betas_path,
            recompute_betas=args.recompute_betas,
            train_before=args.train_before,
            train_years=args.train_years,
            index_excel=index_excel,
            min_train_obs=args.min_train_obs,
        )
    except Exception as e:
        print(f"错误: 残差化失败: {e}")
        return
    raw = stock_df.get('future_return_raw')
    if raw is not None:
        diff = (stock_df['future_return'] - raw).abs()
        print(f"  残差与原始收益 |差| 均值: {diff.mean():.6f}，中位数: {diff.median():.6f}")
    print(f"  残差化后有效记录: {len(stock_df.dropna(subset=['future_return']))} 条")

    dates = sorted(stock_df['dt'].dropna().unique())
    unbuyable_map = load_unbuyable_stocks(data_csv, dates)
    if unbuyable_map:
        n_excl = sum(len(s) for s in unbuyable_map.values())
        print(f"  已加载涨停/停牌过滤: {len(unbuyable_map)} 天共 {n_excl} 条不可买入记录")

    code_to_industry = {}
    if neutralize:
        try:
            from factor_gen.industry_neutralize import load_industry_from_industry_sw_all
        except ImportError:
            from industry_neutralize import load_industry_from_industry_sw_all
        industry_dir = os.path.join(base_dir, 'industry_sw_all')
        code_to_industry = load_industry_from_industry_sw_all(industry_dir)
        print(f"  已预加载行业映射（industry + 历史成分）: {len(code_to_industry)} 只股票")

    print("\n[2/4] 加载 alpha 因子并计算 IC/ICIR（残差收益）...")
    alpha_files = sorted(
        [f for f in os.listdir(alpha_dir) if re.match(r'alpha\d+\.csv$', f)],
        key=lambda x: int(re.search(r'alpha(\d+)', x).group(1)),
    )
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
                    merged = add_industry_and_neutralize(
                        merged, 'alpha', base_dir,
                        mcap_col='总市值(万元)' if '总市值(万元)' in merged.columns else None,
                        code_to_industry=code_to_industry,
                    )
                    merged = merged.drop(columns=['alpha']).rename(columns={'alpha_neutral': 'alpha'})
                    merged = merged[['dt', '代码', 'alpha', 'future_return']]
                mean_ic, icir = compute_ic_icir(merged, exclude_last_day=True)
                quantile_stats = compute_quantile_ic_icir(merged, n_quantiles=10, exclude_last_day=True)
                results.append({
                    'alpha': alpha_name, 'ic': mean_ic, 'icir': icir, 'quantile_stats': quantile_stats,
                })
                print(f"  {alpha_name} 计算完毕")
            except Exception as e:
                results.append({
                    'alpha': alpha_name, 'ic': np.nan, 'icir': np.nan, 'quantile_stats': {},
                })
                print(f"  {alpha_name} 计算失败: {e}")
    else:
        initargs = (stock_df, base_dir, neutralize, unbuyable_map, code_to_industry)
        chunksize = max(1, len(tasks) // (n_workers * 4))
        with Pool(processes=n_workers, initializer=_init_worker, initargs=initargs) as pool:
            raw_results = pool.map(_eval_one_alpha, tasks, chunksize=chunksize)
        results = []
        for r in raw_results:
            r.pop('error', None)
            results.append(r)

    print("\n[3/5] 按 IC 从高到低排序结果（残差收益）")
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

    rank_path = os.path.join(alpha_dir, 'ic_icir_residual_ranking.csv')
    df_out = df_res[['alpha', 'ic', 'icir']].copy()
    df_out.to_csv(rank_path, index=False, encoding='utf-8-sig')
    print(f"\n  IC/ICIR 排名已保存至: {rank_path}")

    quantile_out_path = os.path.join(alpha_dir, 'quantile_ic_icir_residual.txt')
    lines = []
    lines.append("各因子 10 分位 IC/ICIR 分析（指数残差收益）")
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

    high_ic = df_res[
        (df_res['ic'].notna() & (df_res['ic'].abs() > 0.01)) |
        (df_res['icir'].notna() & (df_res['icir'].abs() > 0.2))
    ]
    if len(high_ic) >= 2:
        print("\n[4/5] |IC|>0.01 或 |ICIR|>0.2 因子皮尔逊相关性...")
        alphas_high = high_ic['alpha'].tolist()
        print(f"  共 {len(alphas_high)} 个因子: {', '.join(alphas_high)}")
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
            corr_path = os.path.join(alpha_dir, 'ic_high_pearson_corr_residual.csv')
            corr_mat.round(6).to_csv(corr_path)
            print(f"\n  已保存至: {corr_path}")
            kept = filter_by_correlation(corr_mat, alphas_high, threshold=0.7)
            removed = [a for a in alphas_high if a not in kept]
            print(f"\n  剔除相关性>0.7的冗余因子: {len(removed)} 个 -> {removed}")
            print(f"  保留因子 ({len(kept)} 个): {', '.join(kept)}")
            if len(kept) >= 2:
                corr_kept = corr_mat.loc[kept, kept]
                corr_kept_path = os.path.join(alpha_dir, 'ic_high_pearson_corr_residual_kept.csv')
                corr_kept.round(6).to_csv(corr_kept_path)
                print(f"  保留因子相关性矩阵已保存至: {corr_kept_path}")
    elif len(high_ic) == 1:
        print(f"\n[4/5] 满足筛选条件的仅 1 个因子 ({high_ic['alpha'].iloc[0]})，跳过相关性计算")
    else:
        print("\n[4/5] 无满足筛选条件的因子（|IC|>0.01 或 |ICIR|>0.2），跳过相关性计算")


if __name__ == '__main__':
    main()
