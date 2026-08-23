#!/usr/bin/env python3
"""构造市场状态向量 m_t（参考 MASTER 的 Market-Guided Gating）。
从 csi800_jq_index_daily.csv 生成每日市场状态向量，保存到 factor_cache/market_state_vector.csv。

m_t 维度（共 19 维）：
  收益率统计（d'∈{5,10,20,60}）：均值、标准差 → 8 维
  成交量统计（d'∈{5,10,20,60}，用 log(volume)）：均值、标准差 → 8 维
  当日 pct_change、ret_5d、ret_20d → 3 维

各维度用训练集（2025年前）mean/std 做 z-score 标准化，保存标准化参数供预测用。"""
import os, sys, json
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

index_csv = os.path.join(BASE, "data", "csi800_jq_index_daily.csv")
out_csv = os.path.join(BASE, "factor_cache", "market_state_vector.csv")
out_meta = os.path.join(BASE, "factor_cache", "market_state_meta.json")

idx = pd.read_csv(index_csv)
idx = idx.rename(columns={"trade_date": "dt"})
idx["dt"] = pd.to_datetime(idx["dt"])
idx = idx.sort_values("dt").reset_index(drop=True)

close = idx["close"].to_numpy(dtype=float)
pct = idx["pct_change"].to_numpy(dtype=float)  # 当日收益率%
vol = idx["volume"].to_numpy(dtype=float)
log_vol = np.log1p(vol)

WINDOWS = [5, 10, 20, 60]
feats = {}
for w in WINDOWS:
    feats[f"ret_mean_{w}"] = pd.Series(pct).rolling(w, min_periods=1).mean().to_numpy()
    feats[f"ret_std_{w}"] = pd.Series(pct).rolling(w, min_periods=2).std().to_numpy()
    feats[f"vol_mean_{w}"] = pd.Series(log_vol).rolling(w, min_periods=1).mean().to_numpy()
    feats[f"vol_std_{w}"] = pd.Series(log_vol).rolling(w, min_periods=2).std().to_numpy()
# 累计收益
feats["ret_5d"] = (close / np.roll(close, 5) - 1.0) * 100.0
feats["ret_5d"][:5] = np.nan
feats["ret_20d"] = (close / np.roll(close, 20) - 1.0) * 100.0
feats["ret_20d"][:20] = np.nan
feats["pct_change"] = pct

FEAT_NAMES = [f"ret_mean_{w}" for w in WINDOWS] + [f"ret_std_{w}" for w in WINDOWS] + \
             [f"vol_mean_{w}" for w in WINDOWS] + [f"vol_std_{w}" for w in WINDOWS] + \
             ["ret_5d", "ret_20d", "pct_change"]

out = pd.DataFrame({"dt": idx["dt"]})
for name in FEAT_NAMES:
    out[name] = feats[name]

# 训练集（2025年前）统计量做 z-score
train_mask = out["dt"] < pd.Timestamp("2025-01-01")
meta = {}
for name in FEAT_NAMES:
    arr = out[name].to_numpy(dtype=float)
    train_arr = arr[train_mask.to_numpy()]
    m = float(np.nanmean(train_arr)) if not np.isnan(np.nanmean(train_arr)) else 0.0
    s = float(np.nanstd(train_arr)) if not np.isnan(np.nanstd(train_arr)) else 1.0
    if not np.isfinite(s) or s == 0:
        s = 1.0
    out[name] = (out[name] - m) / s
    out[name] = out[name].fillna(0.0).clip(-5, 5)
    meta[name] = {"mean": m, "std": s}

out.to_csv(out_csv, index=False, encoding="utf-8-sig")
with open(out_meta, "w", encoding="utf-8") as f:
    json.dump({"features": FEAT_NAMES, "scale": meta}, f, indent=2)
print(f"已保存: {out_csv} ({len(out)} 天, {len(FEAT_NAMES)} 维)")
print(f"已保存: {out_meta}")
print(f"特征: {FEAT_NAMES}")
print(f"训练集(2025前)样本: {train_mask.sum()} 天")
