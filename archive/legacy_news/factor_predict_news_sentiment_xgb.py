#!/usr/bin/env python3
"""
新闻情感因子预测（XGBoost），流程对齐 factor_predict.py / factor_predict_xgb.py。

需先运行 factor_train_news_sentiment_xgb，默认缓存 factor_cache_news_xgb。

用法:
  python3 -m factor_gen.factor_predict_news_sentiment_xgb --cache-dir factor_cache_news_xgb --top 5 --out data/predict_news_xgb.csv
  python3 -m factor_gen.factor_predict_news_sentiment_xgb --start-date 2025-01-01 --end-date 2025-12-31 --top 5 --out data/predict_news_xgb.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("请安装 xgboost: pip install xgboost") from e

try:
    from .factor_train_news_sentiment import _scale_matrix
    from .factor_predict import (
        FILTER_UNBUYABLE,
        load_factor_values,
        load_unbuyable_stocks,
        load_alpha_names,
        load_index_pct,
        load_index_residualize_betas,
        compute_future_return_nd,
        run_prediction_with_vol_lambda,
        _compute_monthly_metrics,
    )
    from .industry_neutralize import get_industry_for_df
    from .index_data import index_data_path
    from .stock_data import stock_data_path
except ImportError:
    _PKG = os.path.dirname(os.path.abspath(__file__))
    if _PKG not in sys.path:
        sys.path.insert(0, _PKG)
    from factor_train_news_sentiment import _scale_matrix
    from factor_predict import (
        FILTER_UNBUYABLE,
        load_factor_values,
        load_unbuyable_stocks,
        load_alpha_names,
        load_index_pct,
        load_index_residualize_betas,
        compute_future_return_nd,
        run_prediction_with_vol_lambda,
        _compute_monthly_metrics,
    )
    from industry_neutralize import get_industry_for_df
    from index_data import index_data_path
    from stock_data import stock_data_path

FACTOR_CACHE_NEWS_XGB = 'factor_cache_news_xgb'


def load_xgb_model_meta(cache_dir: str) -> dict:
    path = os.path.join(cache_dir, 'xgb_model_meta.json')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"XGB 元数据不存在: {path}，请先运行 factor_train_news_sentiment_xgb"
        )
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_xgb_model(cache_dir: str) -> xgb.XGBRegressor:
    path = os.path.join(cache_dir, 'xgb_model.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"XGBoost 模型不存在: {path}")
    model = xgb.XGBRegressor()
    model.load_model(path)
    return model


def load_valid_exprs(cache_dir: str) -> list[tuple[int, str]]:
    path = os.path.join(cache_dir, 'alpha_expressions.json')
    with open(path, 'r', encoding='utf-8') as f:
        exprs = json.load(f)
    return [(int(e['alpha_idx']), e['expression']) for e in exprs if 'alpha_idx' in e and 'expression' in e]


def build_xgb_news_predictor(cache_dir: str):
    """按新闻训练同款 daily_cross_section + global_scale 标准化后 XGB 预测。"""
    meta = load_xgb_model_meta(cache_dir)
    model = load_xgb_model(cache_dir)
    valid_exprs = load_valid_exprs(cache_dir)
    feature_columns = meta.get('feature_columns') or [f'alpha_{i}' for i, _ in valid_exprs]
    global_scale_columns = meta.get('global_scale_columns') or {}
    xgb_params = meta.get('xgb_params') or {}
    best_iter = xgb_params.get('best_iteration')

    def predict(factor_df: pd.DataFrame) -> pd.Series:
        missing = [c for c in feature_columns if c not in factor_df.columns]
        if missing:
            raise ValueError(f"因子表缺少特征列: {missing[:5]}...")
        X = factor_df[feature_columns].astype(float).copy()
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        if 'dt' not in factor_df.columns:
            raise ValueError("factor_df 需含 dt 列以做按日横截面标准化")
        X_scaled, _ = _scale_matrix(
            X,
            factor_df['dt'],
            valid_exprs,
            global_scale_columns=global_scale_columns,
        )
        X_arr = np.clip(np.nan_to_num(X_scaled.values.astype(np.float64), nan=0.0), -5.0, 5.0)
        pred_kw = {}
        if best_iter is not None:
            pred_kw['iteration_range'] = (0, int(best_iter) + 1)
        pred = model.predict(X_arr, **pred_kw)
        return pd.Series(pred, index=factor_df.index)

    return predict, feature_columns, meta


def _print_strategy_stats(combined_df, args, time_desc: str, top_k: int) -> None:
    """与 factor_predict 一致的回测统计输出。"""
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

    if 'future_return' not in combined_df.columns:
        return

    daily_strategy_return = combined_df.groupby('dt')['future_return'].mean()
    if len(daily_strategy_return) > 1 and args.future_days >= 1:
        sorted_dates = sorted(daily_strategy_return.index)
        to_drop = sorted_dates[-args.future_days:] if len(sorted_dates) >= args.future_days else [sorted_dates[-1]]
        daily_strategy_return = daily_strategy_return.drop(to_drop, errors='ignore')
    daily_strategy_return = daily_strategy_return.dropna()
    if len(daily_strategy_return) < 2:
        return

    print(f"  统计效果时已排除最后{args.future_days}天（未来{args.future_days}日收益未出）")
    mean_daily_raw = float(daily_strategy_return.mean())
    if abs(mean_daily_raw) > 0.5:
        daily_strategy_return = daily_strategy_return / 100.0
    mean_daily = float(daily_strategy_return.mean())
    std_daily = float(daily_strategy_return.std()) or 1e-10
    n_days = len(daily_strategy_return)
    total_return = float(daily_strategy_return.sum())
    sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0
    cum = daily_strategy_return.cumsum()
    dd = cum - cum.cummax()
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
    print(f"单日组合最大跌幅: {min_daily:.4%}  （{pd.Timestamp(daily_strategy_return.idxmin()).date()}）")
    print(f"卡玛比率 (Calmar): {calmar:.4f}")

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
    cost_series = pd.Series(daily_costs, index=sorted_dates).reindex(daily_strategy_return.index, fill_value=0.0)
    total_cost = float(cost_series.sum())
    print(f"\n交易手续费: 期间累计 {total_cost:.4%}")
    daily_net = daily_strategy_return - cost_series
    total_return_net = float(daily_net.sum())
    max_dd_net = float((-(daily_net.cumsum() - daily_net.cumsum().cummax())).max()) if len(daily_net) else 0.0
    calmar_net = (total_return_net / max_dd_net) if max_dd_net > 0 else (total_return_net if total_return_net <= 0 else np.inf)
    print(f"扣除手续费后: 累计收益 {total_return_net:.4%}, 最大回撤 {max_dd_net:.4%}, 卡玛 {calmar_net:.4f}")

    monthly_df = _compute_monthly_metrics(combined_df, daily_strategy_return, cost_series)
    if not monthly_df.empty:
        print("\n" + "=" * 60)
        print("分月评测指标")
        print("=" * 60)
        for _, row in monthly_df.iterrows():
            plr_str = "∞" if (np.isinf(row['profit_loss_ratio']) and row['profit_loss_ratio'] > 0) else (
                f"{row['profit_loss_ratio']:.2f}" if np.isfinite(row['profit_loss_ratio']) else "N/A"
            )
            calmar_s = f"{row['calmar']:.4f}" if np.isfinite(row['calmar']) else "N/A"
            print(f"\n  {row['month']}: {int(row['n_days'])} 个交易日")
            print(f"    累计收益: {row['total_return']:.4%}, 日均: {row['mean_daily']:.4%}, 夏普: {row['sharpe']:.4f}, "
                  f"最大回撤: {row['max_dd']:.4%}, 卡玛: {calmar_s}")
            print(f"    日胜率: {row['win_rate_daily']:.2%}, 个股胜率: {row['win_rate_stock']:.2%}, 盈亏比: {plr_str}")
            print(f"    扣费后累计: {row['total_return_net']:.4%}")


def _save_predict_csv(combined_df, args, cache_dir: str, base_dir: str, data_csv: str, alpha_cols_out: list) -> None:
    ret_col = f'未来{args.future_days}日真实收益率' if args.future_days > 1 else '第二天真实收益率'
    base_cols = ['dt', '代码', 'predicted_future_return']
    out_df = combined_df[base_cols + alpha_cols_out].copy() if alpha_cols_out else combined_df[base_cols].copy()
    alpha_names = load_alpha_names(cache_dir)
    alpha_cols_renamed = [alpha_names.get(c, c) for c in alpha_cols_out]
    if alpha_cols_out and alpha_names:
        out_df = out_df.rename(columns=dict(zip(alpha_cols_out, alpha_cols_renamed)))

    if 'future_return' in combined_df.columns:
        out_df[ret_col] = combined_df['future_return'].values
    else:
        out_df[ret_col] = np.nan

    beta_df = load_index_residualize_betas(cache_dir)
    if beta_df is not None:
        out_df = out_df.merge(beta_df, on='代码', how='left')
    else:
        out_df['b0'] = np.nan
        out_df['b1'] = np.nan

    index_excel = index_data_path(base_dir)
    if os.path.exists(index_excel):
        try:
            out_df['指数涨跌幅'] = pd.to_datetime(out_df['dt']).map(load_index_pct(index_excel))
        except Exception:
            out_df['指数涨跌幅'] = np.nan
    else:
        out_df['指数涨跌幅'] = np.nan

    if os.path.exists(data_csv):
        try:
            name_df = pd.read_csv(data_csv, encoding='utf-8-sig', usecols=['代码', '简称'])
            name_df = name_df.drop_duplicates(subset=['代码'], keep='first')
            out_df = out_df.merge(name_df, on='代码', how='left').rename(columns={'简称': '股票名称'})
        except Exception:
            out_df['股票名称'] = ''
    else:
        out_df['股票名称'] = ''

    out_df['dt'] = pd.to_datetime(out_df['dt']).dt.normalize()
    out_df['代码'] = out_df['代码'].astype(str)
    out_df['总市值(万元)'] = np.nan
    try:
        out_df['行业类型'] = get_industry_for_df(out_df[['dt', '代码']].copy(), base_dir)
    except Exception:
        out_df['行业类型'] = '未知'

    # 总市值从 data_csv (jq panel) 读取
    if os.path.exists(data_csv):
        try:
            mcap_df = pd.read_csv(data_csv, encoding='utf-8-sig', usecols=['dt', '代码', '总市值(万元)'])
            mcap_df['dt'] = pd.to_datetime(mcap_df['dt']).dt.normalize()
            mcap_df['代码'] = mcap_df['代码'].astype(str)
            mcap_df = mcap_df.drop_duplicates(subset=['dt', '代码'], keep='first')
            mcap_merged = out_df[['dt', '代码']].merge(mcap_df, on=['dt', '代码'], how='left')
            out_df['总市值(万元)'] = mcap_merged['总市值(万元)']
        except Exception as e:
            print(f"  警告: 从 data-csv 合并总市值失败: {e}")

    col_order = [
        'dt', '代码', '股票名称', 'b0', 'b1', '行业类型', '总市值(万元)',
        'predicted_future_return', ret_col,
    ] + alpha_cols_renamed + ['指数涨跌幅']
    out_df = out_df[[c for c in col_order if c in out_df.columns]]

    out_dir = os.path.join(base_dir, 'data')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(args.out))
    out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"\n预测结果已保存: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description='新闻情感因子预测（XGBoost）')
    parser.add_argument('--cache-dir', type=str, default=None)
    parser.add_argument('--out', type=str, default=None)
    parser.add_argument('--data-csv', type=str, default=None)
    parser.add_argument('--last-days', type=int, default=1)
    parser.add_argument('--last-months', type=float, default=None)
    parser.add_argument('--start-date', type=str, default=None)
    parser.add_argument('--end-date', type=str, default=None)
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--future-days', type=int, default=1)
    parser.add_argument('--vol-window', type=int, default=20)
    parser.add_argument('--vol-lambda', type=float, default=0.0)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_NEWS_XGB)
    data_csv = args.data_csv or stock_data_path(base_dir)

    print("=" * 60)
    print("新闻情感因子预测（XGBoost）")
    print("=" * 60)
    print(f"  缓存: {cache_dir}")

    print("\n[1/4] 加载因子值...")
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    print(f"  因子值: {factor_df.shape[0]} 行")

    unique_dates = sorted(factor_df['dt'].dropna().unique())
    if args.start_date or args.end_date:
        start_ts = pd.Timestamp(args.start_date) if args.start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(unique_dates[-1])
        dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        time_desc = f"固定区间 {start_ts.date()} ~ {end_ts.date()} 共{len(dates_to_use)}个交易日"
    elif args.last_months:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=args.last_months)
        dates_to_use = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
        time_desc = f"最近{args.last_months}个月共{len(dates_to_use)}个交易日"
    else:
        last_n = max(1, args.last_days)
        dates_to_use = unique_dates[-last_n:] if len(unique_dates) >= last_n else unique_dates
        time_desc = f"最后{len(dates_to_use)}天"

    if args.start_date is None and args.end_date is None and unique_dates:
        if not dates_to_use or dates_to_use[-1] != unique_dates[-1]:
            dates_to_use = sorted(set(dates_to_use) | {unique_dates[-1]})
    print(f"  取 {time_desc}")

    print("\n[2/4] 加载 XGBoost 模型...")
    predict_fn, feature_columns, xgb_meta = build_xgb_news_predictor(cache_dir)
    gs = xgb_meta.get('global_scale_columns') or {}
    label = '残差' if xgb_meta.get('residualize_label') else '原始'
    print(f"  特征数: {len(feature_columns)}，训练标签: {label}次日收益")
    if gs:
        print(f"  标准化: {len(gs)} 列全样本 z-score + 其余按日横截面")
    print(f"  预测: score - λ*vol_{args.vol_window}d，λ={args.vol_lambda}")

    if 'future_return' in factor_df.columns:
        vol_df = factor_df[['dt', '代码', 'future_return']].sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(
            lambda x: x.rolling(args.vol_window, min_periods=2).std()
        )
    else:
        vol_df = factor_df[['dt', '代码']].copy()
        vol_df['vol_20d'] = 0.0

    unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}
    if unbuyable_map:
        print(f"  涨停/停牌过滤: {len(unbuyable_map)} 天")

    print("\n[3/4] 计算预测值并选股...")
    ret_nd = None
    if args.future_days > 1:
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
        except Exception as e:
            print(f"  警告: N 日收益加载失败 {e}")

    combined_df, _ = run_prediction_with_vol_lambda(
        factor_df, vol_df, dates_to_use, predict_fn, args.vol_lambda, args.top,
        ret_nd=ret_nd, future_days=args.future_days, unbuyable_map=unbuyable_map,
    )
    if combined_df is None:
        print("无预测结果")
        return

    _print_strategy_stats(combined_df, args, time_desc, args.top)

    if args.out:
        alpha_cols_out = sorted(
            [c for c in combined_df.columns if c.startswith('alpha_') and c[6:].isdigit()],
            key=lambda x: int(x.split('_')[1]),
        )
        _save_predict_csv(combined_df, args, cache_dir, base_dir, data_csv, alpha_cols_out)


if __name__ == '__main__':
    main()
