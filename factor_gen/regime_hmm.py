#!/usr/bin/env python3
"""HMM 市场状态识别（3 状态：bull/sideways/bear）。
- 特征：ret_1d, vol_20d, adx_14, ret_20d（标准化）
- 训练：用 2025-01-01 之前数据拟合 GaussianHMM(3)
- 预测：对 2025-2026 做前向滤波（避免 Viterbi 回看偏差）
- 状态映射：按训练集各状态平均收益排序，最高=bull，最低=bear
- 输出 market_regime_hmm.csv + 回测对比规则法"""
import os, sys, json
import numpy as np, pandas as pd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "factor_gen"))
from hmmlearn.hmm import GaussianHMM
from stock_data import stock_data_path

cache_dir = os.path.join(BASE_DIR, "factor_cache")
index_csv = os.path.join(BASE_DIR, "data", "csi800_jq_index_daily.csv")
out_csv = os.path.join(cache_dir, "market_regime_hmm.csv")

# ---------- 1. 读指数 + 构造特征 ----------
idx = pd.read_csv(index_csv)
idx = idx.rename(columns={"trade_date": "dt", "pct_change": "ret_1d", "close": "close"})
idx["dt"] = pd.to_datetime(idx["dt"])
idx = idx.sort_values("dt").reset_index(drop=True)
close = idx["close"].to_numpy(dtype=float)

# ADX(14) —— 用 close 代 high/low（指数只有 close）
adx_w = 14
up = np.diff(np.log(close), prepend=close[0])
plus_dm = np.where(up > 0, up, 0.0)
minus_dm = np.where(up < 0, -up, 0.0)
atr = pd.Series(np.abs(up)).rolling(adx_w).mean().to_numpy()
plus_di = 100 * pd.Series(plus_dm).rolling(adx_w).mean().to_numpy() / np.where(atr==0,1,atr)
minus_di = 100 * pd.Series(minus_dm).rolling(adx_w).mean().to_numpy() / np.where(atr==0,1,atr)
dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di+minus_di)==0,1,(plus_di+minus_di))
adx = pd.Series(dx).rolling(adx_w).mean().to_numpy()
idx["adx_14"] = adx

# ret_20d（20日累计收益%）
ret_w = 20
ret20 = (close / np.roll(close, ret_w) - 1.0) * 100.0
ret20[:ret_w] = np.nan
idx["ret_20d"] = ret20

# vol_20d（年化波动率%）
vol_w = 20
log_rets = np.diff(np.log(close), prepend=close[0])
vol = pd.Series(log_rets).rolling(vol_w).std().to_numpy() * np.sqrt(252) * 100
idx["vol_20d"] = vol

idx = idx.dropna(subset=["ret_1d","vol_20d","adx_14","ret_20d"]).reset_index(drop=True)

FEATS = ["ret_1d", "vol_20d", "adx_14", "ret_20d"]
X_all = idx[FEATS].to_numpy(dtype=float)
# 全局标准化（用训练集统计量）
train_mask = idx["dt"] < pd.Timestamp("2025-01-01")
mu = X_all[train_mask.to_numpy()].mean(axis=0)
sd = X_all[train_mask.to_numpy()].std(axis=0)
X_norm = (X_all - mu) / sd

# ---------- 2. 训练 HMM（用 2025 前数据）----------
print(f"训练集: {train_mask.sum()} 天 (2025-01-01 之前)")
X_train = X_norm[train_mask.to_numpy()]
hmm = GaussianHMM(n_components=3, covariance_type="full", n_iter=200, random_state=42, tol=1e-4)
hmm.fit(X_train)
print(f"HMM 训练完成。状态均值(标准化空间):\n{hmm.means_}")

# ---------- 3. 状态映射：按训练集各状态平均 ret_1d 排序 ----------
train_states = hmm.predict(X_train)
train_df = idx[train_mask].copy()
train_df["state"] = train_states
state_ret = train_df.groupby("state")["ret_1d"].mean()
print(f"\n各状态训练集平均日收益:\n{state_ret}")
order = state_ret.sort_values().index.tolist()  # 升序
state_map = {order[0]: "bear", order[1]: "sideways", order[2]: "bull"}
print(f"状态映射: {state_map}")

# ---------- 4. 前向滤波预测 2025-2026（避免 Viterbi 回看）----------
# 手动前向算法：逐日计算 P(state_t | obs_1..t)
def forward_filter(hmm, X):
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal
    n = len(X)
    T = n
    log_prob = np.zeros((T, hmm.n_components))
    logstart = np.log(hmm.startprob_ + 1e-300)
    logtrans = np.log(hmm.transmat_ + 1e-300)
    means, covars = hmm.means_, hmm.covars_
    emit0 = np.array([multivariate_normal.logpdf(X[0], mean=means[k], cov=covars[k]) for k in range(hmm.n_components)])
    log_prob[0] = logstart + emit0
    log_prob[0] = log_prob[0] - logsumexp(log_prob[0])
    for t in range(1, T):
        emit = np.array([multivariate_normal.logpdf(X[t], mean=means[k], cov=covars[k]) for k in range(hmm.n_components)])
        for k in range(hmm.n_components):
            log_prob[t, k] = emit[k] + logsumexp(logtrans[:, k] + log_prob[t-1])
        log_prob[t] = log_prob[t] - logsumexp(log_prob[t])
    return log_prob

test_mask = ~train_mask
X_test = X_norm[test_mask.to_numpy()]
test_df = idx[test_mask].copy().reset_index(drop=True)
print(f"\n预测集: {len(test_df)} 天 (2025-01-01 之后)")

log_prob = forward_filter(hmm, X_test)
proba = np.exp(log_prob)  # 前向滤波概率
pred_states = proba.argmax(axis=1)
test_df["state"] = pred_states
test_df["regime"] = test_df["state"].map(state_map)
test_df["prob_bull"] = proba[:, state_map_inv_bull] if False else proba[:, [k for k,v in state_map.items() if v=="bull"][0]]
test_df["prob_side"] = proba[:, [k for k,v in state_map.items() if v=="sideways"][0]]
test_df["prob_bear"] = proba[:, [k for k,v in state_map.items() if v=="bear"][0]]

# ---------- 5. 输出 ----------
out = test_df[["dt","close","ret_1d","ret_20d","vol_20d","adx_14","regime","prob_bull","prob_side","prob_bear"]].copy()
out.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"\n已保存: {out_csv}")
print(f"\nHMM 状态分布(2025-2026):")
print(out["regime"].value_counts().to_string())

# ---------- 6. 回测对比 ----------
print("\n" + "="*70)
print("回测对比 2025-2026:")
print("="*70)
from factor_gen.regime_backtest import predict_with_config, precompute_features
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_category_map, load_unbuyable_stocks, FILTER_UNBUYABLE,
)
from factor_gen.regime_grid_search import WEIGHT_CURRENT

factor_df = load_factor_values(cache_dir)
factor_df["dt"] = pd.to_datetime(factor_df["dt"])
unique_dates = sorted(factor_df["dt"].dropna().unique())
dates_to_use = [d for d in unique_dates if pd.Timestamp("2025-01-01") <= pd.Timestamp(d) <= pd.Timestamp("2026-12-31")]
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
data_csv = stock_data_path(BASE_DIR)
unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}

# 规则法（当前）
rule_df = pd.read_csv(os.path.join(cache_dir, "market_regime_daily.csv"))
rule_df["dt"] = pd.to_datetime(rule_df["dt"])
_, m_rule, s_rule = predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
    rule_df, WEIGHT_CURRENT, top_k=5, vol_lambda=0.0, vol_df=vol_df,
    unbuyable_map=unbuyable_map, ret_nd=None, future_days=1)
print(f"规则法:   收益 {m_rule['total_return_net']:>7.2%} 回撤 {-m_rule['min_daily']:>6.2%} 卡玛 {m_rule['calmar']:>6.3f} | bull {s_rule['bull']:>3} bear {s_rule['bear']:>3} side {s_rule['sideways']:>3}")

# HMM
hmm_regime = out[["dt","regime"]].copy()
_, m_hmm, s_hmm = predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
    hmm_regime, WEIGHT_CURRENT, top_k=5, vol_lambda=0.0, vol_df=vol_df,
    unbuyable_map=unbuyable_map, ret_nd=None, future_days=1)
print(f"HMM:      收益 {m_hmm['total_return_net']:>7.2%} 回撤 {-m_hmm['min_daily']:>6.2%} 卡玛 {m_hmm['calmar']:>6.3f} | bull {s_hmm['bull']:>3} bear {s_hmm['bear']:>3} side {s_hmm['sideways']:>3}")
