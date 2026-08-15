#!/usr/bin/env python3
"""对比 bull_ret 阈值在 2025-2026 的表现（固定 bull_adx=20, crisis=0.85）。"""
import os, sys
import numpy as np, pandas as pd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "factor_gen"))
from factor_gen.regime_grid_search import build_regime_grid, WEIGHT_CURRENT
from factor_gen.regime_backtest import predict_with_config, precompute_features
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_category_map, load_unbuyable_stocks, FILTER_UNBUYABLE,
)
from stock_data import stock_data_path

cache_dir = os.path.join(BASE_DIR, "factor_cache")
data_csv = stock_data_path(BASE_DIR)
index_csv = os.path.join(BASE_DIR, "data", "csi800_jq_index_daily.csv")

factor_df = load_factor_values(cache_dir)
factor_df["dt"] = pd.to_datetime(factor_df["dt"])
unique_dates = sorted(factor_df["dt"].dropna().unique())
dates_to_use = [d for d in unique_dates if pd.Timestamp("2025-01-01") <= pd.Timestamp(d) <= pd.Timestamp("2026-12-31")]
print(f"区间 2025-2026 共{len(dates_to_use)}天")

scaling_params = load_scaling_params(cache_dir)
linear_params = load_linear_weights(cache_dir)
scale_per_stock = None
if linear_params.get("scale_mode") == "per_stock":
    try: scale_per_stock = load_scaling_params_per_stock(cache_dir)
    except FileNotFoundError: pass
name_map = load_alpha_names(cache_dir)
predict_fn, _ = build_linear_predictor(scaling_params, linear_params, scale_per_stock, rolling_history_df=factor_df, name_map=name_map)
category_map = load_category_map(cache_dir)
X_by_date = precompute_features(factor_df, predict_fn, dates_to_use)
vol_df = None
if "future_return" in factor_df.columns:
    vol_df = factor_df[["dt","代码","future_return"]].copy().sort_values(["代码","dt"])
    vol_df["vol_20d"] = vol_df.groupby("代码")["future_return"].transform(lambda x: x.rolling(20,min_periods=2).std())
unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}

# 固定 bull_adx=20, crisis=0.85, 对比 bull_ret
configs = {
    "bull_ret=1.5%": (14, 20, 20, 20.0, 1.5, 0.85),
    "bull_ret=3.0%": (14, 20, 20, 20.0, 3.0, 0.85),
    "bull_ret=5.0%(当前)": (14, 20, 20, 20.0, 5.0, 0.85),
}
results = []
for name, (adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis_v) in configs.items():
    regime_df = build_regime_grid(index_csv, adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis_v)
    _, m, s = predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
        regime_df, WEIGHT_CURRENT, top_k=5, vol_lambda=0.0, vol_df=vol_df,
        unbuyable_map=unbuyable_map, ret_nd=None, future_days=1)
    results.append({"config": name, "return": m["total_return_net"], "max_dd": -m["min_daily"],
                    "calmar": m["calmar"], "bear": s["bear"], "bull": s["bull"], "sideways": s["sideways"]})

print("\n" + "="*90)
print(f"{'配置':<20} {'收益':>8} {'回撤':>8} {'卡玛':>7} {'bear':>5} {'bull':>5} {'side':>5}")
print("-"*90)
for r in results:
    print(f"{r['config']:<20} {r['return']:>7.2%} {r['max_dd']:>7.2%} {r['calmar']:>7.3f} {r['bear']:>5} {r['bull']:>5} {r['sideways']:>5}")
print("="*90)

# 查 6/12-6/22 在 bull_ret=1.5% 下的 regime
regime_df = build_regime_grid(index_csv, 14, 20, 20, 20.0, 1.5, 0.85)
regime_df['dt'] = pd.to_datetime(regime_df['dt'])
sub = regime_df[(regime_df['dt'] >= '2026-06-12') & (regime_df['dt'] <= '2026-06-22')]
print("\nbull_ret=1.5% 时 6/12-6/22 的 regime:")
print(sub[['dt','ret_20d','adx_14','regime']].to_string(index=False))
