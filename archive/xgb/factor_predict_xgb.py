#!/usr/bin/env python3
"""
加载 factor_cache_xgb 中的因子值与 XGBoost 模型，预测第二天收益率。
与 factor_predict 用法相同，仅模型为 XGBoost（需先运行 factor_train_xgb）。

用法:
  python -m factor_gen.factor_predict_xgb --last-days 5 --top 5 --out data/xgb_result.csv
  python3 factor_predict_xgb.py --cache-dir factor_cache_xgb --top 5 --out data/predict_linear_xgb.csv
"""

import os
import json
import argparse
import pandas as pd
import numpy as np

try:
    import xgboost as xgb
except ImportError:
    raise ImportError("请安装 xgboost: pip install xgboost")

try:
    from industry_neutralize import get_industry_for_df
except ImportError:
    from industry_neutralize import get_industry_for_df

# 复用 factor_predict 中的函数
from index_data import index_data_path
from stock_data import stock_data_path
from factor_predict import (
    FILTER_UNBUYABLE,
    load_unbuyable_stocks,
    compute_future_return_nd,
    load_index_pct,
    _get_factor_values_path,
    load_factor_values,
    load_scaling_params,
    load_alpha_names,
    _compute_metrics,
    _compute_monthly_metrics,
    run_prediction_with_vol_lambda,
)
from factor_train_xgb import FACTOR_CACHE_XGB


def load_xgb_model_meta(cache_dir: str) -> dict:
    """XGB 标准化元数据（板块 rolling 列等）。"""
    path = os.path.join(cache_dir, 'xgb_model_meta.json')
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_xgb_model(cache_dir: str) -> xgb.XGBRegressor:
    """加载 XGBoost 模型"""
    path = os.path.join(cache_dir, 'xgb_model.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"XGBoost 模型不存在: {path}，请先运行 factor_train_xgb")
    model = xgb.XGBRegressor()
    model.load_model(path)
    return model


def build_xgb_predictor(
    scaling_params: dict,
    model: xgb.XGBRegressor,
    *,
    xgb_meta: dict | None = None,
    rolling_history_df: pd.DataFrame | None = None,
    name_map: dict | None = None,
):
    """构建 XGBoost 预测函数（板块列 rolling z-score + 按股票 rolling 列直接用原值 + 其余列 mean/std）。"""
    meta = xgb_meta or {}
    rolling_cols = list(meta.get('rolling_scale_columns') or [])
    per_stock_rolling_cols = list(meta.get('per_stock_rolling_columns') or [])
    roll_window = int(meta.get('rolling_scale_window', 20))
    roll_min_periods = int(meta.get('rolling_scale_min_periods', 10))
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
    model_cols = list(meta.get('model_feature_columns') or [])
    if model_cols:
        model_cols = [c for c in model_cols if c in alpha_cols and c not in onehot_cols]
        rolling_cols = [c for c in rolling_cols if c in model_cols]
        per_stock_rolling_cols = [c for c in per_stock_rolling_cols if c in model_cols]
    else:
        model_cols = [c for c in alpha_cols if c not in onehot_cols]

    def prepare_features(factor_df: pd.DataFrame) -> pd.DataFrame:
        X = factor_df[alpha_cols].astype(float).copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        if rolling_cols and rolling_lookup is not None and 'dt' in factor_df.columns:
            dt_norm = pd.to_datetime(factor_df['dt']).dt.normalize()
            for c in rolling_cols:
                if c not in X.columns:
                    continue
                mapped = dt_norm.map(
                    rolling_lookup[c] if c in rolling_lookup.columns else pd.Series(dtype=float)
                )
                X[c] = mapped.fillna(0.0).values
        global_cols = [c for c in model_cols if c not in rolling_cols and c not in per_stock_rolling_cols]
        for c in global_cols:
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
        return X[model_cols].fillna(0).clip(-1e6, 1e6)

    def predict(factor_df: pd.DataFrame) -> pd.Series:
        X = prepare_features(factor_df)
        pred = model.predict(X.values)
        return pd.Series(pred, index=factor_df.index)

    return predict, alpha_cols, prepare_features


def main():
    parser = argparse.ArgumentParser(description='因子预测（XGBoost）：加载 xgb_model.json 预测收益率')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help=f'缓存目录，默认 <项目根>/{FACTOR_CACHE_XGB}')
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
    parser.add_argument('--search-vol-lambda', action='store_true')
    parser.add_argument(
        '--sector-filter-window',
        type=int,
        default=None,
        help='预测后板块动量窗口（交易日数，任意正整数），默认读 xgb_model_meta.json 或 5',
    )
    parser.add_argument(
        '--sector-filter-top-n',
        type=int,
        default=None,
        help='保留动量最高的 N 个板块，默认读 xgb_model_meta.json 或 10',
    )
    parser.add_argument(
        '--sector-filter',
        action='store_true',
        help='启用预测后板块动量筛选（默认关闭；也可读 xgb_model_meta.json 中 sector_post_filter.enabled）',
    )
    parser.add_argument(
        '--no-sector-filter',
        action='store_true',
        help='显式禁用预测后板块动量筛选',
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = args.cache_dir or os.path.join(base_dir, FACTOR_CACHE_XGB)
    data_csv = args.data_csv or stock_data_path(base_dir)

    print("=" * 60)
    print("因子预测（XGBoost）")
    print("=" * 60)

    print("\n[1/4] 加载因子值...")
    factor_df = load_factor_values(cache_dir)
    factor_df['dt'] = pd.to_datetime(factor_df['dt'])
    unique_dates = sorted(factor_df['dt'].dropna().unique())

    if args.start_date or args.end_date:
        start_ts = pd.Timestamp(args.start_date) if args.start_date else pd.Timestamp(unique_dates[0])
        end_ts = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(unique_dates[-1])
        dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        time_desc = f"固定区间 {start_ts.date()} ~ {end_ts.date()}"
    elif args.last_months:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=args.last_months)
        dates_to_use = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
        time_desc = f"最近{args.last_months}个月"
    else:
        last_n = max(1, args.last_days)
        dates_to_use = unique_dates[-last_n:] if len(unique_dates) >= last_n else unique_dates
        time_desc = f"最后{len(dates_to_use)}天"

    if args.start_date is None and args.end_date is None and unique_dates and (not dates_to_use or dates_to_use[-1] != unique_dates[-1]):
        dates_to_use = sorted(set(dates_to_use) | {unique_dates[-1]})

    print(f"  取 {time_desc}")

    print("\n[2/4] 加载 XGBoost 模型...")
    scaling_params = load_scaling_params(cache_dir)
    xgb_meta = load_xgb_model_meta(cache_dir)
    model = load_xgb_model(cache_dir)
    name_map = load_alpha_names(cache_dir)
    rolling_cols = xgb_meta.get('rolling_scale_columns') or []
    per_stock_roll_cols = xgb_meta.get('per_stock_rolling_columns') or []
    model_n = len(xgb_meta.get('model_feature_columns') or [])
    if model_n:
        print(f"  模型特征: {model_n} 列（不含行业 one-hot、板块宽表）")
    elif rolling_cols or per_stock_roll_cols:
        w = xgb_meta.get('rolling_scale_window', 20)
        parts = []
        if rolling_cols:
            parts.append(f"板块 rolling{w}（{len(rolling_cols)} 列）")
        if per_stock_roll_cols:
            parts.append(f"按股票 rolling {len(per_stock_roll_cols)} 列")
        parts.append("全样本 mean/std")
        print(f"  标准化: {' + '.join(parts)}")
    predict_fn, alpha_cols, _ = build_xgb_predictor(
        scaling_params,
        model,
        xgb_meta=xgb_meta,
        rolling_history_df=factor_df,
        name_map=name_map,
    )
    try:
        from sector_post_filter import SectorPostFilterConfig, build_sector_momentum_lookup
    except ImportError:
        from factor_gen.sector_post_filter import SectorPostFilterConfig, build_sector_momentum_lookup
    saved_sf = xgb_meta.get('sector_post_filter') or {}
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
        print(f"  板块后筛选: 近 {sector_cfg.window} 日动量 top {sector_cfg.top_n} 板块内选股")

    if 'future_return' in factor_df.columns:
        vol_df = factor_df[['dt', '代码', 'future_return']].copy()
        vol_df = vol_df.sort_values(['代码', 'dt'])
        vol_df['vol_20d'] = vol_df.groupby('代码')['future_return'].transform(lambda x: x.rolling(args.vol_window, min_periods=2).std())
    else:
        vol_df = factor_df[['dt', '代码']].copy()
        vol_df['vol_20d'] = 0.0

    unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}

    if args.search_vol_lambda:
        ret_nd = None
        if args.future_days > 1:
            try:
                ret_nd = compute_future_return_nd(data_csv, args.future_days)
            except Exception:
                pass
        lambdas = [round(i / 100, 2) for i in range(101)]
        print(f"\n[3/4] 搜索 vol-lambda...")
        results = []
        for lam in lambdas:
            _, metrics = run_prediction_with_vol_lambda(
                factor_df, vol_df, dates_to_use, predict_fn, lam, args.top,
                ret_nd=ret_nd, future_days=args.future_days, unbuyable_map=unbuyable_map,
                sector_filter_config=sector_cfg,
                sector_momentum_lookup=sector_mom_lookup,
                base_dir=base_dir,
            )
            results.append({'vol_lambda': lam, 'total_return_net': metrics['total_return_net'], 'min_daily': metrics['min_daily'], 'calmar': metrics['calmar']})
        df_res = pd.DataFrame(results)
        df_res['score'] = df_res['total_return_net'] + 0.5 * df_res['min_daily']
        best_idx = df_res['score'].idxmax()
        best_lam = df_res.loc[best_idx, 'vol_lambda']
        print(f"推荐 vol-lambda = {best_lam:.2f}")
        args.vol_lambda = best_lam

    print(f"\n[3/4] 计算预测值并选股...")
    ret_nd = None
    if args.future_days > 1:
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
        except Exception as e:
            print(f"  警告: 加载 N 日收益率失败 {e}，将使用 {FACTOR_CACHE_XGB} 的次日收益")
    combined_df, metrics = run_prediction_with_vol_lambda(
        factor_df, vol_df, dates_to_use, predict_fn, args.vol_lambda, args.top,
        ret_nd=ret_nd, future_days=args.future_days, unbuyable_map=unbuyable_map,
        sector_filter_config=sector_cfg,
        sector_momentum_lookup=sector_mom_lookup,
        base_dir=base_dir,
    )

    if combined_df is None:
        print("无预测结果")
        return

    top_k = args.top
    ret_label = f"未来{args.future_days}日" if args.future_days > 1 else "第二天"
    valid = combined_df['predicted_future_return'].notna()
    print(f"\n[4/4] 结果（{time_desc}，每天前 {top_k} 只）")
    print("=" * 60)
    print(f"总行数: {len(combined_df)}")
    print(f"预测{ret_label}收益率 - 均值: {combined_df.loc[valid, 'predicted_future_return'].mean():.6f}")
    if 'future_return' in combined_df.columns:
        both = combined_df[['predicted_future_return', 'future_return']].dropna(how='any')
        if len(both) > 1:
            corr = both['predicted_future_return'].corr(both['future_return'])
            print(f"预测值与真实{ret_label}收益率相关系数: {corr:.6f}")

    # 策略收益、夏普、最大回撤、手续费、卡玛（排除最后 future_days 天，因其收益未出）
    if 'future_return' in combined_df.columns:
        daily_strategy_return = combined_df.groupby('dt')['future_return'].mean()
        if len(daily_strategy_return) > 1 and args.future_days >= 1:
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

            # 手续费（与 _compute_metrics 保持一致）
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

    if args.out:
        base_cols = ['dt', '代码', 'predicted_future_return']
        alpha_cols_out = sorted([c for c in combined_df.columns if c.startswith('alpha_') and c[6:].isdigit()],
                                key=lambda x: int(x.split('_')[1]))
        out_df = combined_df[base_cols + alpha_cols_out].copy() if alpha_cols_out else combined_df[base_cols].copy()
        alpha_names = load_alpha_names(cache_dir)
        alpha_cols_renamed = [alpha_names.get(c, c) for c in alpha_cols_out]
        if alpha_cols_out and alpha_names:
            out_df = out_df.rename(columns=dict(zip(alpha_cols_out, alpha_cols_renamed)))
        ret_col = f'未来{args.future_days}日真实收益率' if args.future_days > 1 else '第二天真实收益率'
        if 'future_return' in combined_df.columns:
            out_df[ret_col] = combined_df['future_return'].values
        else:
            out_df[ret_col] = np.nan
        index_excel = index_data_path(base_dir)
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
        col_order = ['dt', '代码', '股票名称', '行业类型', '总市值(万元)', 'predicted_future_return', ret_col] + alpha_cols_renamed + ['指数涨跌幅']
        out_df = out_df[[c for c in col_order if c in out_df.columns]]
        out_dir = os.path.join(base_dir, 'data')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(args.out))
        out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存: {out_path}")


if __name__ == '__main__':
    main()
