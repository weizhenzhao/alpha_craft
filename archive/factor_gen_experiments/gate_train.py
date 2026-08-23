#!/usr/bin/env python3
"""门控训练（方案B，温和+coef主导版）：coef 全局主导，门控温和调节。
设计：
  - 加载固定 coef/intercept（来自 linear_weights.json，全局主导）
  - 门控 gate = 1 + 0.5*tanh(m_t @ W + b)，范围 [0.5, 1.5]，初始 W=0 退回纯线性
  - 按类别展开到 135 维：gate_per_factor[i] = gate[cat_i]
  - 预测：pred = X @ (coef * gate_per_factor) + intercept
标签：future_return（每只股票次日收益），IC loss（日均 Pearson）。
温和门控防过拟合：即使训练集分布偏移，门控也只能 ±50% 调节 coef。"""
import os, sys, json
import numpy as np, pandas as pd, torch
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "factor_gen"))
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
)
cache = os.path.join(BASE, "factor_cache")

CATS = ["momentum", "mean_reversion", "volatility", "volume_price", "liquidity", "fundamental", "other"]
cat2idx = {c: i for i, c in enumerate(CATS)}
_OTHER_IDX = cat2idx["other"]

factor_df = load_factor_values(cache)
factor_df["dt"] = pd.to_datetime(factor_df["dt"])
lw = load_linear_weights(cache)
coef = np.array(lw["coef"], dtype=np.float32)   # 固定 coef，全局主导
intercept = float(lw["intercept"])             # 固定截距
name_map = load_alpha_names(cache)
cat_map_df = pd.read_csv(os.path.join(cache, "factor_category_map.csv"))
cat_map = dict(zip(cat_map_df["factor"], cat_map_df["category"]))
sp = load_scaling_params(cache)
sps = None
if lw.get("scale_mode") == "per_stock":
    try: sps = load_scaling_params_per_stock(cache)
    except FileNotFoundError: pass
predict_fn, _ = build_linear_predictor(sp, lw, sps, rolling_history_df=factor_df, name_map=name_map)
coef_cols = predict_fn.coef_cols  # 135 个因子列顺序
# 每个因子的类别索引
cat_idx = np.zeros(len(coef_cols), dtype=np.int64)
for i, col in enumerate(coef_cols):
    fname = name_map.get(col, col)
    cat_idx[i] = cat2idx.get(cat_map.get(fname, "other"), _OTHER_IDX)
print(f"coef: {len(coef)}, coef_cols: {len(coef_cols)}, 类别分布: {dict(zip(*np.unique(cat_idx, return_counts=True)))}")

# 训练集: 2025年前
train_df = factor_df[factor_df["dt"] < pd.Timestamp("2025-01-01")].copy()
print(f"训练集: {len(train_df)} 行, {train_df['dt'].nunique()} 天")
# 向量化按日横截面 z-score（与主流程 prepare 的 daily_cross_section 一致，但快得多）
X_raw = train_df[coef_cols].astype(np.float32).replace([np.inf, -np.inf], np.nan)
g = train_df.groupby("dt")[coef_cols]
mean_df = g.transform("mean")
std_df = g.transform("std")
X_all = ((X_raw - mean_df) / std_df).fillna(0).clip(-5, 5).values.astype(np.float32)  # (N, 135)
y_all = train_df["future_return"].values.astype(np.float32)
dt_all = pd.to_datetime(train_df["dt"]).values
valid = np.isfinite(y_all)
X_all = X_all[valid]; y_all = y_all[valid]; dt_all = dt_all[valid]
print(f"X_all: {X_all.shape}, y_all: {y_all.shape} (已剔除 NaN future_return)")

# 市场状态向量
msv = pd.read_csv(os.path.join(cache, "market_state_vector.csv"))
msv["dt"] = pd.to_datetime(msv["dt"])
msv = msv.set_index("dt")
feat_names = json.load(open(os.path.join(cache, "market_state_meta.json")))["features"]
M = msv[feat_names].values.astype(np.float32)
M_dates = msv.index
print(f"市场状态: {M.shape}")

# 按日索引映射
unique_train_dts = sorted(set(pd.Timestamp(d).normalize() for d in dt_all))
dt_to_m = {d: M[M_dates.get_loc(np.datetime64(d))] if np.datetime64(d) in M_dates else np.zeros(len(feat_names), dtype=np.float32) for d in unique_train_dts}
dt_to_pos = {d: i for i, d in enumerate(unique_train_dts)}
day_id = np.array([dt_to_pos[pd.Timestamp(d).normalize()] for d in dt_all], dtype=np.int64)
M_all = np.array([dt_to_m[d] for d in unique_train_dts], dtype=np.float32)  # (N_days, 19)

# PyTorch 门控训练：温和门控 gate = 1 + 0.5*tanh(M@W + b), 范围 [0.5, 1.5]
D = len(feat_names)
N_CATS = len(CATS)
W = torch.zeros(D, N_CATS, requires_grad=True)
b = torch.zeros(N_CATS, requires_grad=True)
coef_t = torch.tensor(coef)
intercept_t = torch.tensor(intercept)
cat_idx_t = torch.tensor(cat_idx)
opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=1e-3)
X_t = torch.tensor(X_all)
y_t = torch.tensor(y_all)
day_id_t = torch.tensor(day_id)
M_t = torch.tensor(M_all)

EPOCHS = 200
n_days = M_t.shape[0]
ones = torch.ones(len(y_t))
day_count = torch.zeros(n_days).scatter_add(0, day_id_t, ones)
day_count_clamped = day_count.clamp(min=1.0)
GATE_SCALE = 0.5  # gate = 1 + 0.5*tanh(...), 范围 [0.5, 1.5]，温和调整防过拟合
for ep in range(EPOCHS):
    opt.zero_grad()
    # 温和门控：gate ∈ [0.5, 1.5]，初始 W=0 时 gate=1（退回纯线性）
    gate_all = 1.0 + GATE_SCALE * torch.tanh(M_t @ W + b)  # (N_days, N_CATS)
    gpf_all = gate_all[:, cat_idx_t]  # (N_days, 135) 按类别展开
    gpf_per_row = gpf_all[day_id_t]  # (N_total, 135)
    pred = (X_t * gpf_per_row) @ coef_t + intercept_t  # coef 主导，门控温和调节
    # 按日 Pearson IC loss（最大化日均排序相关）
    pred_day_sum = torch.zeros(n_days).scatter_add(0, day_id_t, pred)
    y_day_sum = torch.zeros(n_days).scatter_add(0, day_id_t, y_t)
    pred_day_mean = pred_day_sum / day_count_clamped
    y_day_mean = y_day_sum / day_count_clamped
    pred_c = pred - pred_day_mean[day_id_t]
    y_c = y_t - y_day_mean[day_id_t]
    cov = torch.zeros(n_days).scatter_add(0, day_id_t, pred_c * y_c) / day_count_clamped
    var_p = torch.zeros(n_days).scatter_add(0, day_id_t, pred_c * pred_c) / day_count_clamped
    var_y = torch.zeros(n_days).scatter_add(0, day_id_t, y_c * y_c) / day_count_clamped
    denom = torch.sqrt(var_p * var_y) + 1e-8
    pearson_per_day = cov / denom
    valid_day = (var_p > 1e-12) & (var_y > 1e-12)
    ic = pearson_per_day[valid_day].mean()
    loss = -ic
    loss.backward()
    opt.step()
    if (ep+1) % 20 == 0 or ep == 0:
        print(f"epoch {ep+1}: IC={ic.item():.5f}")

# 保存
out = {"W": W.detach().numpy().tolist(), "b": b.detach().numpy().tolist(),
       "categories": CATS, "features": feat_names,
       "coef_cols": coef_cols, "cat_idx": cat_idx.tolist(),
       "gate_scale": GATE_SCALE,
       "mode": "coef_dominant_gentle_gate"}
with open(os.path.join(cache, "gate_weights.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"已保存: {os.path.join(cache, 'gate_weights.json')}")
