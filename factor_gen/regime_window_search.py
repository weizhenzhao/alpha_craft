#!/usr/bin/env python3
"""2025-2026 窗口×阈值联合搜索：固定 bull_adx=20, crisis=0.85, adx_w=14，搜 ret_w × bull_ret。"""
import os, sys, itertools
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

ADX_W = 14; VOL_W = 20; BULL_ADX = 20.0; CRISIS = 0.85
RET_W = [5, 10, 15, 20]
BULL_RET = [1.5, 2.0, 3.0, 5.0]

rows = []
for ret_w, bull_ret in itertools.product(RET_W, BULL_RET):
    regime_df = build_regime_grid(index_csv, ADX_W, ret_w, VOL_W, BULL_ADX, bull_ret, CRISIS)
    _, m, s = predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
        regime_df, WEIGHT_CURRENT, top_k=5, vol_lambda=0.0, vol_df=vol_df,
        unbuyable_map=unbuyable_map, ret_nd=None, future_days=1)
    rows.append({"ret_w": ret_w, "bull_ret": bull_ret, "return": m["total_return_net"],
                 "max_dd": -m["min_daily"], "calmar": m["calmar"],
                 "bear": s["bear"], "bull": s["bull"], "sideways": s["sideways"]})
    print(f"ret_w={ret_w:>2} bull_ret={bull_ret:>4} | ret {m['total_return_net']:>6.2%} dd {-m['min_daily']:>6.2%} calmar {m['calmar']:>6.3f} | bull {s['bull']:>3} bear {s['bear']:>3} side {s['sideways']:>3}")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(BASE_DIR, "data", "regime_window_search_2025_2026.csv"), index=False)

print("\n" + "="*80)
print("按卡玛排序 top8:")
print(res.sort_values("calmar", ascending=False).head(8).to_string(index=False))
print("\n当前生效: ret_w=20, bull_ret=5.0")
