#!/usr/bin/env python3
"""
线性模型选股 SHAP 复盘：解释 predict_linear.csv / predict_linear.xlsx 中每日 top5 的因子贡献。

线性模型下 SHAP 精确解：phi_i = coef_i * x_scaled_i，base = intercept，
与 factor_predict 的 daily_cross_section / rolling 标准化口径一致。

用法:
  python3 factor_gen/explain_linear_shap.py --predict-csv data/predict_linear.csv
  python3 factor_gen/explain_linear_shap.py --predict-xlsx data/predict_linear.xlsx
  python3 factor_gen/explain_linear_shap.py --predict-csv data/predict_linear.csv --out-xlsx data/predict_linear_shap.xlsx
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from explain_xgb_shap import (
    _append_detail_rows,
    _build_driver_table,
    _build_feature_stats,
    _build_monthly_group_stats,
    _display_name,
    _feature_group,
    _load_picks_from_predict_csv,
)
from factor_predict import (
    FACTOR_CACHE_DIR,
    build_linear_predictor,
    load_alpha_names,
    load_factor_values,
    load_linear_weights,
    load_scaling_params,
    load_scaling_params_per_stock,
)


def _read_predict_file(path: str) -> pd.DataFrame:
    if path.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    return pd.read_csv(path, encoding='utf-8-sig', low_memory=False)


def _load_linear_context(base_dir: str, cache_dir: str):
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get('scale_mode') == 'per_stock':
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
        except FileNotFoundError:
            pass
    name_map = load_alpha_names(cache_dir)
    predict_fn, alpha_cols = build_linear_predictor(
        scaling_params,
        linear_params,
        scale_per_stock,
        rolling_history_df=factor_df,
        name_map=name_map,
    )
    coef_cols = list(predict_fn.coef_cols)
    feature_names = [_display_name(c, name_map) for c in coef_cols]
    return {
        'factor_df': factor_df,
        'predict_fn': predict_fn,
        'name_map': name_map,
        'coef_cols': coef_cols,
        'feature_names': feature_names,
        'intercept': float(predict_fn.intercept),
        'coef': np.asarray(predict_fn.coef, dtype=float),
    }


def _compute_linear_shap(picks: pd.DataFrame, predict_fn) -> tuple[np.ndarray, pd.DataFrame]:
    X = predict_fn.prepare(picks)
    coef = np.asarray(predict_fn.coef, dtype=float)
    shap_values = X.values * coef
    return shap_values, X


def _load_picks_from_predict_file(predict_path: str, factor_df: pd.DataFrame) -> pd.DataFrame:
    tmp_csv = predict_path
    if predict_path.lower().endswith(('.xlsx', '.xls')):
        tmp_csv = predict_path + '.__tmp__.csv'
        _read_predict_file(predict_path).to_csv(tmp_csv, index=False, encoding='utf-8-sig')
        try:
            return _load_picks_from_predict_csv(tmp_csv, factor_df)
        finally:
            if os.path.exists(tmp_csv):
                os.remove(tmp_csv)
    return _load_picks_from_predict_csv(predict_path, factor_df)


def _write_xlsx(
    out_path: str,
    *,
    detail_df: pd.DataFrame,
    driver_df: pd.DataFrame,
    feature_stats_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
) -> None:
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        driver_df.to_excel(writer, sheet_name='每日选股驱动', index=False)
        detail_df.to_excel(writer, sheet_name='SHAP明细', index=False)
        feature_stats_df.to_excel(writer, sheet_name='特征统计', index=False)
        summary_df.to_excel(writer, sheet_name='每日分组汇总', index=False)
        monthly_df.to_excel(writer, sheet_name='每月分组汇总', index=False)


def run_shap_from_predict_file(args) -> str:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_DIR)
    out_dir = args.out_dir or os.path.join(base_dir, 'data', 'shap_predict_linear')
    os.makedirs(out_dir, exist_ok=True)

    predict_path = args.predict_csv or args.predict_xlsx
    if not predict_path:
        predict_path = 'data/predict_linear.csv'
    if not os.path.isabs(predict_path):
        predict_path = os.path.join(base_dir, predict_path)

    print('=' * 60)
    print('线性模型 SHAP 批量分析（predict_linear）')
    print('=' * 60)
    print(f'  输入: {predict_path}')

    ctx = _load_linear_context(base_dir, cache_dir)
    picks = _load_picks_from_predict_file(predict_path, ctx['factor_df'])
    if picks.empty:
        raise SystemExit('无匹配样本，请确认 predict 文件与 factor_cache 日期/代码一致')

    print('\n[1/3] 计算线性 SHAP（coef × 标准化特征）...')
    shap_values, X = _compute_linear_shap(picks, ctx['predict_fn'])
    feature_names = ctx['feature_names']
    intercept = ctx['intercept']

    pred_check = picks['predicted_future_return'] if 'predicted_future_return' in picks.columns else np.nan
    recomputed = shap_values.sum(axis=1) + intercept
    if 'predicted_future_return' in picks.columns:
        diff = np.nanmax(np.abs(pd.to_numeric(pred_check, errors='coerce') - recomputed))
        print(f'  样本数: {len(picks)}, 预测校验 max|diff|={diff:.2e}')

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []

    print('\n[2/3] 汇总驱动特征...')
    for i, (_, row) in enumerate(picks.iterrows()):
        code = str(row.get('代码', ''))
        name = str(row.get('名称', row.get('股票名称', '')))
        dt = pd.Timestamp(row['dt']).date()
        pred = row.get('predicted_future_return', recomputed[i])
        fut = row.get('future_return', np.nan)
        row_meta = {
            'dt': dt,
            '代码': code,
            '名称': name,
            'intercept': intercept,
            'predicted_future_return': pred,
            'future_return': fut,
        }
        group_acc = _append_detail_rows(
            detail_rows,
            row_meta,
            shap_values[i],
            X.values[i],
            feature_names,
            args.top_features,
        )
        if i % 500 == 0 and i > 0:
            print(f'  已处理 {i}/{len(picks)}')

    picks_copy = picks.copy()
    picks_copy['_idx'] = range(len(picks_copy))
    for dt, idxs in picks_copy.groupby('dt')['_idx'].apply(list).items():
        acc: dict[str, float] = {}
        for i in idxs:
            sv = shap_values[i]
            for j in np.argsort(np.abs(sv))[::-1][:args.top_features]:
                grp = _feature_group(feature_names[j])
                acc[grp] = acc.get(grp, 0.0) + abs(float(sv[j]))
        for grp, v in sorted(acc.items(), key=lambda x: -x[1]):
            summary_rows.append({'dt': pd.Timestamp(dt).date(), 'feature_group': grp, 'abs_shap_sum': v})

    detail_df = pd.DataFrame(detail_rows)
    driver_df = _build_driver_table(detail_df, driver_n=args.driver_n)
    feature_stats_df = _build_feature_stats(detail_df)
    monthly_df = _build_monthly_group_stats(detail_df)
    summary_df = pd.DataFrame(summary_rows)

    detail_path = os.path.join(out_dir, 'shap_detail.csv')
    driver_path = os.path.join(out_dir, 'shap_selection_drivers.csv')
    stats_path = os.path.join(out_dir, 'shap_feature_stats.csv')
    summary_path = os.path.join(out_dir, 'shap_daily_group_summary.csv')
    monthly_path = os.path.join(out_dir, 'shap_monthly_group_summary.csv')

    detail_df.to_csv(detail_path, index=False, encoding='utf-8-sig')
    driver_df.to_csv(driver_path, index=False, encoding='utf-8-sig')
    feature_stats_df.to_csv(stats_path, index=False, encoding='utf-8-sig')
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    monthly_df.to_csv(monthly_path, index=False, encoding='utf-8-sig')

    xlsx_path = args.out_xlsx
    if xlsx_path:
        if not os.path.isabs(xlsx_path):
            xlsx_path = os.path.join(base_dir, xlsx_path)
        print('\n[3/3] 写入 Excel...')
        _write_xlsx(
            xlsx_path,
            detail_df=detail_df,
            driver_df=driver_df,
            feature_stats_df=feature_stats_df,
            summary_df=summary_df,
            monthly_df=monthly_df,
        )
    else:
        print('\n[3/3] 跳过 Excel（加 --out-xlsx 可输出 xlsx）')

    print('\n完成，输出:')
    print(f'  明细（长表）:     {detail_path}')
    print(f'  选股驱动（宽表）: {driver_path}')
    print(f'  特征统计:         {stats_path}')
    print(f'  每日分组:         {summary_path}')
    print(f'  每月分组:         {monthly_path}')
    if xlsx_path:
        print(f'  Excel 汇总:       {xlsx_path}')
    print('\n最常出现在 top3 驱动位的特征:')
    for _, r in feature_stats_df.head(10).iterrows():
        print(f"  {r['feature']}: {int(r['times_in_top3'])} 次 ({r['pct_in_top3']:.1%})")
    print('=' * 60)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description='线性模型 predict_linear SHAP 分析')
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--out-dir', type=str, default=None)
    parser.add_argument('--predict-csv', type=str, default=None,
                        help='predict_linear.csv 路径')
    parser.add_argument('--predict-xlsx', type=str, default=None,
                        help='predict_linear.xlsx 路径（与 --predict-csv 二选一）')
    parser.add_argument('--out-xlsx', type=str, default='data/predict_linear_shap.xlsx',
                        help='输出 Excel 路径，传空字符串可跳过')
    parser.add_argument('--top-features', type=int, default=8,
                        help='每只票保留 top N 特征写入明细')
    parser.add_argument('--driver-n', type=int, default=5,
                        help='选股驱动宽表每只票列出的特征数')
    args = parser.parse_args()
    if args.out_xlsx == '':
        args.out_xlsx = None
    run_shap_from_predict_file(args)


if __name__ == '__main__':
    main()
