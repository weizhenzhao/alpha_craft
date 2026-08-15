#!/usr/bin/env python3
"""
XGB 选股 SHAP 复盘：解释指定日期 top-K 预测的因子贡献。

SHAP 值作用在「送入 XGB 的尺度」上（板块 rolling20 z-score + 其余列全样本 z-score），
与 factor_predict_xgb 预测口径一致。

用法:
  # 从 predict_linear_xgb.csv 批量分析每日 top5（推荐）
  python3 factor_gen/explain_xgb_shap.py --predict-csv data/predict_linear_xgb.csv

  # 复盘最差日 2025-10-16 的 top5（出瀑布图）
  python3 factor_gen/explain_xgb_shap.py --date 2025-10-16

  # 预设对比日
  python3 factor_gen/explain_xgb_shap.py --preset replay
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import shap
except ImportError as e:
    raise ImportError('请安装 shap: pip install shap') from e

from factor_predict import (
    FILTER_UNBUYABLE,
    load_alpha_names,
    load_factor_values,
    load_scaling_params,
    load_unbuyable_stocks,
    run_prediction_with_vol_lambda,
)
from factor_train_xgb import FACTOR_CACHE_XGB
from factor_predict_xgb import (
    build_xgb_predictor,
    load_xgb_model,
    load_xgb_model_meta,
)
from stock_data import stock_data_path

PRESET_REPLAY_DATES = [
    '2025-10-16',
    '2025-01-02',
    '2025-08-15',
    '2026-01-06',
    '2026-06-05',
]


def _feature_group(name: str) -> str:
    if name.startswith('板块涨跌幅_') or name.startswith('板块上涨家数占比_'):
        return '板块宽表'
    for kw in ('个股动量', '行业动量', '市场动量', '市场波动', '强势股占比'):
        if kw in name:
            return '市场/动量'
    for kw in ('涨跌幅', '成交量', '换手率', '净利润', '营业收入', '净资产', '指数'):
        if kw in name:
            return '行情/基本面'
    if name.startswith('行业类型_') or name.startswith('in_'):
        return '日内/行业哑变量'
    return 'Alpha因子'


def _display_name(alpha_col: str, name_map: dict[str, str]) -> str:
    expr = name_map.get(alpha_col, alpha_col)
    if len(expr) > 48:
        return expr[:45] + '...'
    return expr


def _load_xgb_context(base_dir: str, cache_dir: str):
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    scaling_params = load_scaling_params(cache_dir)
    xgb_meta = load_xgb_model_meta(cache_dir)
    model = load_xgb_model(cache_dir)
    name_map = load_alpha_names(cache_dir)
    predict_fn, alpha_cols, prepare_features = build_xgb_predictor(
        scaling_params,
        model,
        xgb_meta=xgb_meta,
        rolling_history_df=factor_df,
    )
    feature_names = [_display_name(c, name_map) for c in alpha_cols]
    return {
        'factor_df': factor_df,
        'model': model,
        'name_map': name_map,
        'predict_fn': predict_fn,
        'alpha_cols': alpha_cols,
        'prepare_features': prepare_features,
        'feature_names': feature_names,
    }


def _pick_worst_dates(
    factor_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    predict_fn,
    unbuyable_map: dict,
    start: str,
    end: str,
    top_k: int,
    worst_n: int,
) -> list[pd.Timestamp]:
    dates = sorted(
        factor_df.loc[
            (factor_df['dt'] >= pd.Timestamp(start)) & (factor_df['dt'] <= pd.Timestamp(end)),
            'dt',
        ].dropna().unique()
    )
    combined, _ = run_prediction_with_vol_lambda(
        factor_df,
        vol_df,
        dates,
        predict_fn,
        0.0,
        top_k,
        future_days=1,
        unbuyable_map=unbuyable_map,
    )
    if combined is None or combined.empty:
        return []
    daily = combined.groupby('dt')['future_return'].mean().reset_index()
    daily = daily.sort_values('future_return').head(worst_n)
    return [pd.Timestamp(d) for d in daily['dt'].tolist()]


def _select_top_stocks(day_df: pd.DataFrame, predict_fn, top_k: int) -> pd.DataFrame:
    out = day_df.copy()
    out['predicted_future_return'] = predict_fn(out).values
    return out.sort_values('predicted_future_return', ascending=False).head(top_k)


def _save_waterfall(
    explainer: shap.TreeExplainer,
    shap_row: np.ndarray,
    x_row: np.ndarray,
    feature_names: list[str],
    out_path: str,
    title: str,
    top_n: int,
) -> None:
    order = np.argsort(np.abs(shap_row))[::-1][:top_n]
    vals = shap_row[order]
    feats = [feature_names[i] for i in order]
    data = x_row[order]
    base = float(explainer.expected_value)
    if isinstance(base, np.ndarray):
        base = float(base.reshape(-1)[0])

    exp = shap.Explanation(
        values=vals,
        base_values=base,
        data=data,
        feature_names=feats,
    )
    plt.figure(figsize=(10, max(4, 0.35 * len(feats) + 2)))
    shap.plots.waterfall(exp, max_display=top_n, show=False)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()


def _append_detail_rows(
    detail_rows: list[dict],
    row_meta: dict,
    sv: np.ndarray,
    x_row: np.ndarray,
    feature_names: list[str],
    top_features: int,
) -> dict[str, float]:
    group_acc: dict[str, float] = {}
    top_idx = np.argsort(np.abs(sv))[::-1][:top_features]
    for j in top_idx:
        feat_label = feature_names[j]
        grp = _feature_group(feat_label)
        shap_v = float(sv[j])
        detail_rows.append({
            **row_meta,
            'feature': feat_label,
            'feature_group': grp,
            'shap_value': shap_v,
            'feature_value_scaled': float(x_row[j]),
            'shap_rank': int(np.where(top_idx == j)[0][0]) + 1,
        })
        group_acc[grp] = group_acc.get(grp, 0.0) + abs(shap_v)
    return group_acc


def _build_driver_table(detail_df: pd.DataFrame, driver_n: int = 5) -> pd.DataFrame:
    """每只票一行：top-N 驱动特征及 SHAP。"""
    rows = []
    keys = ['dt', '代码']
    for (dt, code), g in detail_df.groupby(keys, sort=False):
        g = g.sort_values('shap_rank')
        base = g.iloc[0][['dt', '代码', '名称', 'predicted_future_return', 'future_return']].to_dict()
        for i in range(driver_n):
            if i < len(g):
                r = g.iloc[i]
                base[f'driver_{i + 1}'] = r['feature']
                base[f'shap_{i + 1}'] = r['shap_value']
                base[f'group_{i + 1}'] = r['feature_group']
            else:
                base[f'driver_{i + 1}'] = ''
                base[f'shap_{i + 1}'] = np.nan
                base[f'group_{i + 1}'] = ''
        rows.append(base)
    return pd.DataFrame(rows)


def _build_feature_stats(detail_df: pd.DataFrame) -> pd.DataFrame:
    top3 = detail_df[detail_df['shap_rank'] <= 3]
    freq = (
        top3.groupby(['feature', 'feature_group'])
        .agg(
            times_in_top3=('shap_rank', 'count'),
            mean_abs_shap_top3=('shap_value', lambda s: float(np.mean(np.abs(s)))),
            mean_shap_top3=('shap_value', 'mean'),
        )
        .reset_index()
    )
    all_stats = (
        detail_df.groupby(['feature', 'feature_group'])
        .agg(
            mean_abs_shap=('shap_value', lambda s: float(np.mean(np.abs(s)))),
            mean_shap=('shap_value', 'mean'),
            n_rows=('shap_value', 'count'),
        )
        .reset_index()
    )
    out = freq.merge(all_stats, on=['feature', 'feature_group'], how='outer')
    out['times_in_top3'] = out['times_in_top3'].fillna(0).astype(int)
    out['pct_in_top3'] = out['times_in_top3'] / max(len(detail_df.groupby(['dt', '代码'])), 1)
    return out.sort_values(['times_in_top3', 'mean_abs_shap_top3'], ascending=False)


def _build_monthly_group_stats(detail_df: pd.DataFrame) -> pd.DataFrame:
    df = detail_df.copy()
    df['month'] = pd.to_datetime(df['dt']).dt.to_period('M').astype(str)
    return (
        df.groupby(['month', 'feature_group'])
        .agg(abs_shap_sum=('shap_value', lambda s: float(np.abs(s).sum())),
             mean_shap=('shap_value', 'mean'),
             n_feature_rows=('shap_value', 'count'))
        .reset_index()
        .sort_values(['month', 'abs_shap_sum'], ascending=[True, False])
    )


def _compute_shap_batch(
    picks: pd.DataFrame,
    prepare_features,
    explainer: shap.TreeExplainer,
    *,
    batch_size: int = 512,
) -> tuple[np.ndarray, pd.DataFrame]:
    X = prepare_features(picks)
    n = len(X)
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sv = explainer.shap_values(X.iloc[start:end].values)
        if isinstance(sv, list):
            sv = sv[0]
        chunks.append(np.asarray(sv, dtype=float))
    return np.vstack(chunks), X


def _load_picks_from_predict_csv(predict_csv: str, factor_df: pd.DataFrame) -> pd.DataFrame:
    pred = pd.read_csv(predict_csv, encoding='utf-8-sig', low_memory=False)
    pred['dt'] = pd.to_datetime(pred['dt'])
    pred['代码'] = pred['代码'].astype(str)
    if '股票名称' in pred.columns and '名称' not in pred.columns:
        pred = pred.rename(columns={'股票名称': '名称'})

    ret_col = next((c for c in ('第二天真实收益率', 'future_return') if c in pred.columns), None)
    pred_cols = ['dt', '代码']
    if '名称' in pred.columns:
        pred_cols.append('名称')
    if 'predicted_future_return' in pred.columns:
        pred_cols.append('predicted_future_return')
    if ret_col:
        pred_cols.append(ret_col)
    pred_meta = pred[pred_cols].drop_duplicates(subset=['dt', '代码'])

    factor_sub = factor_df.copy()
    factor_sub['代码'] = factor_sub['代码'].astype(str)
    picks = pred_meta.merge(factor_sub, on=['dt', '代码'], how='inner')
    print(f'  predict CSV: {len(pred)} 行, {pred["dt"].nunique()} 天')
    print(f'  与 {FACTOR_CACHE_XGB} 匹配: {len(picks)}/{len(pred_meta)} 行')

    if ret_col and ret_col in picks.columns:
        picks = picks.rename(columns={ret_col: 'future_return_csv'})
        if 'future_return' in picks.columns:
            picks['future_return'] = picks['future_return'].fillna(picks['future_return_csv'])
        else:
            picks['future_return'] = picks['future_return_csv']
    return picks


def run_shap_from_predict_csv(args) -> str:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_XGB)
    out_dir = args.out_dir or os.path.join(cache_dir, 'shap_predict_linear_xgb')
    os.makedirs(out_dir, exist_ok=True)

    predict_csv = args.predict_csv
    if not os.path.isabs(predict_csv):
        predict_csv = os.path.join(base_dir, predict_csv)

    print('=' * 60)
    print('XGB SHAP 批量分析（predict CSV）')
    print('=' * 60)
    print(f'  输入: {predict_csv}')

    ctx = _load_xgb_context(base_dir, cache_dir)
    picks = _load_picks_from_predict_csv(predict_csv, ctx['factor_df'])
    if picks.empty:
        raise SystemExit(f'无匹配样本，请确认 predict CSV 与 {FACTOR_CACHE_XGB} 日期/代码一致')

    print('\n[1/4] 构建 TreeExplainer...')
    explainer = shap.TreeExplainer(ctx['model'])

    print(f'\n[2/4] 批量计算 SHAP（{len(picks)} 条）...')
    shap_values, X = _compute_shap_batch(
        picks, ctx['prepare_features'], explainer, batch_size=args.batch_size,
    )

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    feature_names = ctx['feature_names']

    print('\n[3/4] 汇总驱动特征...')
    for i, (_, row) in enumerate(picks.iterrows()):
        code = str(row.get('代码', ''))
        name = str(row.get('名称', ''))
        dt = pd.Timestamp(row['dt']).date()
        pred = row.get('predicted_future_return', np.nan)
        fut = row.get('future_return', np.nan)
        if pd.isna(pred) and 'predicted_future_return_pred' in row.index:
            pred = row['predicted_future_return_pred']

        row_meta = {
            'dt': dt,
            '代码': code,
            '名称': name,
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

    # daily group summary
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

    if args.save_waterfall:
        print('\n[4/4] 生成瀑布图（仅最差日）...')
        driver_df['_strat_ret'] = pd.to_numeric(driver_df['future_return'], errors='coerce')
        worst_days = (
            driver_df.groupby('dt')['_strat_ret'].mean().sort_values().head(args.waterfall_days).index.tolist()
        )
        day_dir_root = os.path.join(out_dir, 'waterfall')
        for dt in worst_days:
            sub = picks[picks['dt'] == pd.Timestamp(dt)]
            if sub.empty:
                continue
            day_dir = os.path.join(day_dir_root, pd.Timestamp(dt).strftime('%Y%m%d'))
            os.makedirs(day_dir, exist_ok=True)
            idxs = sub.index.tolist()
            pos_map = {orig: pos for pos, orig in enumerate(picks.index)}
            for orig_idx in idxs:
                pos = pos_map[orig_idx]
                row = picks.loc[orig_idx]
                code = str(row['代码'])
                name = str(row.get('名称', ''))
                pred = row.get('predicted_future_return', np.nan)
                fut = row.get('future_return', np.nan)
                fut_s = f'{float(fut):.4%}' if pd.notna(fut) else 'N/A'
                title = f'{dt} {code} {name} pred={float(pred):.4%} T+1={fut_s}'
                _save_waterfall(
                    explainer,
                    shap_values[pos],
                    X.values[pos],
                    feature_names,
                    os.path.join(day_dir, f'{code.replace(".", "_")}.png'),
                    title,
                    args.top_features,
                )
    else:
        print('\n[4/4] 跳过瀑布图（加 --save-waterfall 可生成最差日图示）')

    print('\n完成，输出:')
    print(f'  明细（长表）:     {detail_path}')
    print(f'  选股驱动（宽表）: {driver_path}')
    print(f'  特征统计:         {stats_path}')
    print(f'  每日分组:         {summary_path}')
    print(f'  每月分组:         {monthly_path}')
    print('\n最常出现在 top3 驱动位的特征:')
    for _, r in feature_stats_df.head(10).iterrows():
        print(f"  {r['feature']}: {int(r['times_in_top3'])} 次 ({r['pct_in_top3']:.1%})")
    print('=' * 60)
    return out_dir


def run_shap_replay(args) -> str:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_XGB)
    out_dir = args.out_dir or os.path.join(cache_dir, 'shap_replay')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 60)
    print('XGB SHAP 复盘')
    print('=' * 60)

    ctx = _load_xgb_context(base_dir, cache_dir)
    factor_df = ctx['factor_df']
    predict_fn = ctx['predict_fn']
    prepare_features = ctx['prepare_features']
    feature_names = ctx['feature_names']
    model = ctx['model']

    vol_df = factor_df[['dt', '代码', 'future_return']].copy().sort_values(['代码', 'dt'])
    vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
        lambda x: x.rolling(20, min_periods=2).std()
    )

    data_csv = args.data_csv or stock_data_path(base_dir)
    if args.preset == 'worst':
        unbuyable = (
            load_unbuyable_stocks(data_csv, factor_df['dt'].tolist())
            if FILTER_UNBUYABLE else {}
        )
        dates = _pick_worst_dates(
            factor_df, vol_df, predict_fn, unbuyable,
            args.start_date, args.end_date, args.top, args.worst_n,
        )
        print(f'  自动选取最差 {len(dates)} 天: {[d.date() for d in dates]}')
    elif args.preset == 'replay':
        dates = [pd.Timestamp(d) for d in PRESET_REPLAY_DATES]
    elif args.date:
        dates = [pd.Timestamp(d.strip()) for d in args.date.split(',') if d.strip()]
    else:
        raise SystemExit('请指定 --date、--preset replay 或 --preset worst')

    unbuyable = load_unbuyable_stocks(data_csv, dates) if FILTER_UNBUYABLE else {}

    print('\n[1/3] 构建 TreeExplainer...')
    explainer = shap.TreeExplainer(model)

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []

    print('\n[2/3] 计算 SHAP 并出图...')
    for dt in dates:
        day_df = factor_df[factor_df['dt'] == dt].copy()
        excl = unbuyable.get(pd.Timestamp(dt).normalize(), set())
        if excl:
            filtered = day_df[~day_df['代码'].astype(str).isin(excl)]
            if len(filtered) > 0:
                day_df = filtered
        if day_df.empty:
            print(f'  跳过 {dt.date()}：无数据')
            continue

        picks = _select_top_stocks(day_df, predict_fn, args.top)
        shap_values, X = _compute_shap_batch(picks, prepare_features, explainer, batch_size=args.batch_size)

        day_tag = pd.Timestamp(dt).strftime('%Y%m%d')
        day_dir = os.path.join(out_dir, day_tag)
        os.makedirs(day_dir, exist_ok=True)

        group_acc: dict[str, float] = {}
        for i, (_, row) in enumerate(picks.iterrows()):
            code = str(row.get('代码', ''))
            name = str(row.get('名称', row.get('股票名称', '')))
            pred = float(row['predicted_future_return'])
            fut = row.get('future_return', np.nan)
            fut_s = f'{float(fut):.4%}' if pd.notna(fut) else 'N/A'

            sv = shap_values[i]
            x_row = X.values[i]
            title = f'{dt.date()} {code} {name}  pred={pred:.4%}  T+1={fut_s}'
            png_name = f'{code.replace(".", "_")}.png'
            _save_waterfall(
                explainer, sv, x_row, feature_names,
                os.path.join(day_dir, png_name), title, args.top_features,
            )

            acc = _append_detail_rows(
                detail_rows,
                {
                    'dt': dt.date(),
                    '代码': code,
                    '名称': name,
                    'predicted_future_return': pred,
                    'future_return': fut,
                },
                sv, x_row, feature_names, args.top_features,
            )
            for k, v in acc.items():
                group_acc[k] = group_acc.get(k, 0.0) + v

            print(f'  {dt.date()} {code} {name}: pred={pred:.4%} T+1={fut_s} → {png_name}')

        for grp, acc in sorted(group_acc.items(), key=lambda x: -x[1]):
            summary_rows.append({
                'dt': dt.date(),
                'feature_group': grp,
                'abs_shap_sum_top5': acc,
            })

    detail_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)
    detail_path = os.path.join(out_dir, 'shap_detail.csv')
    summary_path = os.path.join(out_dir, 'shap_group_summary.csv')
    detail_df.to_csv(detail_path, index=False, encoding='utf-8-sig')
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')

    print('\n[3/3] 保存汇总')
    print(f'  明细 CSV: {detail_path}')
    print(f'  分组汇总: {summary_path}')
    print(f'  瀑布图目录: {out_dir}/<日期>/')
    print('=' * 60)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description='XGB 选股 SHAP 复盘')
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--out-dir', type=str, default=None)
    parser.add_argument('--predict-csv', type=str, default=None,
                        help='从 predict CSV 读取每日已选股票，如 data/predict_linear_xgb.csv')
    parser.add_argument('--date', type=str, default=None, help='逗号分隔日期')
    parser.add_argument('--preset', type=str, default='replay', choices=['replay', 'worst'])
    parser.add_argument('--start-date', type=str, default='2025-01-01')
    parser.add_argument('--end-date', type=str, default='2026-06-26')
    parser.add_argument('--worst-n', type=int, default=3)
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--top-features', type=int, default=8,
                        help='每只票保留 top N 特征写入明细')
    parser.add_argument('--driver-n', type=int, default=5,
                        help='选股驱动宽表每只票列出的特征数')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--save-waterfall', action='store_true',
                        help='predict-csv 模式下为策略最差日生成瀑布图')
    parser.add_argument('--waterfall-days', type=int, default=5)
    args = parser.parse_args()

    if args.predict_csv:
        run_shap_from_predict_csv(args)
    else:
        run_shap_replay(args)


if __name__ == '__main__':
    main()
