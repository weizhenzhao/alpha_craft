#!/usr/bin/env python3
"""确认新配置 market_regime_daily.csv 的真实回测结果。"""
import os, sys
import pandas as pd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "factor_gen"))
from factor_gen.regime_backtest import predict_with_config, precompute_features
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_category_map, load_unbuyable_stocks, FILTER_UNBUYABLE,
)
from factor_gen.regime_grid_search import WEIGHT_CURRENT
from stock_data import stock_data_path

cache_dir = os.path.join(BASE_DIR, "factor_cache")
data_csv = stock_data_path(BASE_DIR)
factor_df = load_factor_values(cache_dir); factor_df["dt"] = pd.to_datetime(factor_df["dt"])
unique_dates = sorted(factor_df["dt"].dropna().unique())
dates_to_use = [d for d in unique_dates if pd.Timestamp("2025-01-01") <= pd.Timestamp(d) <= pd.Timestamp("2026-12-31")]
scaling_params = load_scaling_params(cache_dir); linear_params = load_linear_weights(cache_dir)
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

regime_df = pd.read_csv(os.path.join(cache_dir, "market_regime_daily.csv"))
regime_df["dt"] = pd.to_datetime(regime_df["dt"])
_, m, s = predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
    regime_df, WEIGHT_CURRENT, top_k=5, vol_lambda=0.0, vol_df=vol_df,
    unbuyable_map=unbuyable_map, ret_nd=None, future_days=1)
print(f"新配置 (vol_w=10,ret_w=10,bull_ret=1.5,crisis=0.85) 真实回测 2025-2026:")
print(f"  收益 {m['total_return_net']:.2%}  回撤 {-m['min_daily']:.2%}  卡玛 {m['calmar']:.3f}")
print(f"  bull {s['bull']}  bear {s['bear']}  side {s['sideways']}")
