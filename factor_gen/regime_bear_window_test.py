#!/usr/bin/env python3
"""D 配置下 bear 窗口/阈值联合测试：crisis_vol × ret_window × vol_window。"""
import os, sys, itertools
import numpy as np, pandas as pd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "factor_gen"))
from factor_gen.regime_backtest import predict_with_config, precompute_features
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_category_map, load_unbuyable_stocks, FILTER_UNBUYABLE,
)
from factor_gen.regime_grid_search import WEIGHT_CURRENT, SIDE_ADX, SIDE_VOL
from stock_data import stock_data_path

cache_dir = os.path.join(BASE_DIR, "factor_cache")
data_csv = stock_data_path(BASE_DIR)
index_csv = os.path.join(BASE_DIR, "data", "csi800_jq_index_daily.csv")

def build_regime(index_csv, adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis_vol):
    idx = pd.read_csv(index_csv)
    idx = idx.rename(columns={"trade_date": "dt", "pct_change": "ret_1d"})
    idx["dt"] = pd.to_datetime(idx["dt"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("dt").reset_index(drop=True)
    close = idx["close"].to_numpy(dtype=float)
    adx = np.full(len(close), np.nan)
    if len(close) > adx_w * 2:
        up = np.diff(np.log(close), prepend=close[0])
        plus_dm = np.where(up > 0, up, 0.0); minus_dm = np.where(up < 0, -up, 0.0)
        atr = pd.Series(np.abs(up)).rolling(adx_w).mean().to_numpy()
        plus_di = 100 * pd.Series(plus_dm).rolling(adx_w).mean().to_numpy() / np.where(atr==0,1,atr)
        minus_di = 100 * pd.Series(minus_dm).rolling(adx_w).mean().to_numpy() / np.where(atr==0,1,atr)
        dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di+minus_di)==0,1,(plus_di+minus_di))
        adx = pd.Series(dx).rolling(adx_w).mean().to_numpy()
    idx["adx_14"] = adx
    ret = (close / np.roll(close, ret_w) - 1.0) * 100.0; ret[:ret_w] = np.nan
    idx["ret_20d"] = ret
    log_rets = np.diff(np.log(close), prepend=close[0])
    vol = pd.Series(log_rets).rolling(vol_w).std().to_numpy() * np.sqrt(252) * 100
    idx["vol_20d"] = vol
    vol_p = pd.Series(vol).rolling(min_periods=1, window=len(vol)).rank(pct=True).to_numpy()
    idx["vol_pctile_20d"] = vol_p
    ret_arr = idx["ret_20d"].to_numpy(); adx_arr = idx["adx_14"].to_numpy()
    regime = np.full(len(close), "sideways", dtype=object)
    crisis = (vol_p > crisis_vol) & (ret_arr < 0)
    regime[crisis] = "bear"
    bull = (adx_arr > bull_adx) & (ret_arr > bull_ret) & (~crisis)
    regime[bull] = "bull"
    side = (adx_arr < SIDE_ADX) & (vol_p < SIDE_VOL) & (~crisis) & (~bull)
    regime[side] = "sideways"
    invalid = idx[["adx_14", "ret_20d", "vol_20d"]].isna().any(axis=1)
    regime = np.where(invalid, "sideways", regime)
    idx["regime"] = regime; idx["dt"] = pd.to_datetime(idx["dt"])
    return idx[["dt", "close", "ret_20d", "vol_20d", "vol_pctile_20d", "adx_14", "regime"]]

factor_df = load_factor_values(cache_dir); factor_df["dt"] = pd.to_datetime(factor_df["dt"])
unique_dates = sorted(factor_df["dt"].dropna().unique())
dates_to_use = [d for d in unique_dates if pd.Timestamp("2025-01-01") <= pd.Timestamp(d) <= pd.Timestamp("2026-12-31")]
print(f"区间 2025-2026 共{len(dates_to_use)}天 (bull: adx_w=14, bull_adx=20, bull_ret=1.5)")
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

ADX_W=14; BULL_ADX=20.0; BULL_RET=1.5
CRISIS = [0.85, 0.70]
RET_W = [10, 5]
VOL_W = [20, 10]

print(f"\n{'crisis':>7} {'ret_w':>5} {'vol_w':>5} {'收益':>8} {'回撤':>8} {'卡玛':>7} {'bear':>5} {'bull':>5} {'side':>5}")
print("-"*72)
rows=[]
for crisis_v, ret_w, vol_w in itertools.product(CRISIS, RET_W, VOL_W):
    regime_df = build_regime(index_csv, ADX_W, ret_w, vol_w, BULL_ADX, BULL_RET, crisis_v)
    _, m, s = predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
        regime_df, WEIGHT_CURRENT, top_k=5, vol_lambda=0.0, vol_df=vol_df,
        unbuyable_map=unbuyable_map, ret_nd=None, future_days=1)
    print(f"{crisis_v:>7.2f} {ret_w:>5} {vol_w:>5} {m['total_return_net']:>7.2%} {-m['min_daily']:>7.2%} {m['calmar']:>7.3f} {s['bear']:>5} {s['bull']:>5} {s['sideways']:>5}")
    rows.append({"crisis":crisis_v,"ret_w":ret_w,"vol_w":vol_w,"return":m["total_return_net"],"calmar":m["calmar"],"bear":s["bear"],"bull":s["bull"],"side":s["sideways"]})

print("\n当前 D 基准: crisis=0.85, ret_w=10, vol_w=20 → 收益85.85%, 卡玛5.696, bear22")
