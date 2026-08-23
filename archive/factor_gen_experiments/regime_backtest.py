#!/usr/bin/env python3
"""P4: Regime-aware 参数回测框架。

系统化对比不同 regime 参数配置的回测效果：
  1. 因子权重乘数（bull/sideways 下动量/均值回归的倍率）
  2. regime 判定阈值（危机波动分位、ADX、收益率阈值）

用法:
  python -m factor_gen.regime_backtest --last-months 6
  python -m factor_gen.regime_backtest --start-date 2025-01-01 --end-date 2026-12-31
"""
from __future__ import annotations
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_regime_data, load_category_map, _compute_metrics,
    compute_future_return_nd,
)
from stock_data import stock_data_path


# ===== 参数网格 =====

# 因子权重乘数配置
WEIGHT_CONFIGS = {
    "current": {
        "bull":     {"momentum": 1.2, "mean_reversion": 0.5},
        "sideways": {"momentum": 0.6, "mean_reversion": 1.3},
    },
    "aggressive": {
        "bull":     {"momentum": 1.5, "mean_reversion": 0.3},
        "sideways": {"momentum": 0.3, "mean_reversion": 1.5},
    },
    "mild": {
        "bull":     {"momentum": 1.1, "mean_reversion": 0.8},
        "sideways": {"momentum": 0.8, "mean_reversion": 1.1},
    },
    "no_tilt": {
        "bull":     {"momentum": 1.0, "mean_reversion": 1.0},
        "sideways": {"momentum": 1.0, "mean_reversion": 1.0},
    },
    "mom_strong": {
        "bull":     {"momentum": 1.5, "mean_reversion": 0.5},
        "sideways": {"momentum": 0.5, "mean_reversion": 1.0},
    },
    "mr_strong": {
        "bull":     {"momentum": 1.0, "mean_reversion": 0.5},
        "sideways": {"momentum": 0.5, "mean_reversion": 1.5},
    },
}

# regime 判定阈值配置
THRESHOLD_CONFIGS = {
    "current":      {"crisis_vol_pctile": 0.80, "bull_adx": 25, "bull_ret": 5.0, "side_adx": 20, "side_vol": 0.40},
    "sensitive":     {"crisis_vol_pctile": 0.70, "bull_adx": 20, "bull_ret": 3.0, "side_adx": 25, "side_vol": 0.50},
    "conservative":  {"crisis_vol_pctile": 0.85, "bull_adx": 30, "bull_ret": 8.0, "side_adx": 15, "side_vol": 0.30},
}

print("framework loaded")


# ===== 核心：重新计算 regime 标签 =====

def recompute_regime(regime_df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """用新阈值重新计算 regime 标签（不重算 ADX/波动率等特征）。"""
    df = regime_df.copy()
    adx = df["adx_14"].to_numpy()
    ret = df["ret_20d"].to_numpy()
    vol_p = df["vol_pctile_20d"].to_numpy()

    regime = np.full(len(df), "sideways", dtype=object)
    crisis = (vol_p > thresholds["crisis_vol_pctile"]) & (ret < 0)
    regime[crisis] = "bear"
    bull = (adx > thresholds["bull_adx"]) & (ret > thresholds["bull_ret"]) & (~crisis)
    regime[bull] = "bull"
    side = (adx < thresholds["side_adx"]) & (vol_p < thresholds["side_vol"]) & (~crisis) & (~bull)
    regime[side] = "sideways"

    invalid = df[["adx_14", "ret_20d", "vol_20d"]].isna().any(axis=1)
    regime = np.where(invalid, "sideways", regime)  # 无效数据默认 sideways（不空仓）
    df["regime"] = regime
    return df


# ===== 核心：预计算标准化特征 =====

def precompute_features(factor_df, predict_fn, dates_to_use):
    """预计算所有日期的标准化特征矩阵，返回 {dt_norm: X_model_df}。"""
    # 只保留需要的日期，避免对全量 2500+ 天做标准化
    dates_set = {pd.Timestamp(d).normalize() for d in dates_to_use}
    factor_df_filtered = factor_df[pd.to_datetime(factor_df["dt"]).dt.normalize().isin(dates_set)].copy()
    X_all = predict_fn.prepare(factor_df_filtered)
    result = {}
    for d in dates_to_use:
        dt_norm = pd.Timestamp(d).normalize()
        mask = factor_df_filtered["dt"] == d
        if mask.any():
            result[dt_norm] = X_all[mask]
    return result


# ===== 核心：用指定权重配置预测 =====

def predict_with_config(X_by_date, factor_df, predict_fn, name_map, category_map,
                         regime_df, weight_config, top_k=5, vol_lambda=0.0,
                         vol_df=None, unbuyable_map=None, ret_nd=None,
                         future_days=1):
    """用指定权重配置运行预测，返回 (combined_df, metrics, stats)。"""
    base_coef = predict_fn.coef.copy()
    intercept = predict_fn.intercept
    coef_cols = predict_fn.coef_cols

    # 预建 coef 索引 → category
    idx_to_category = []
    for col in coef_cols:
        factor_name = name_map.get(col, col)
        idx_to_category.append(category_map.get(factor_name, "other"))

    # 预计算每个 regime 的调整后 coef
    adjusted_coefs = {}
    for regime_key in ["bull", "sideways"]:
        cfg = weight_config.get(regime_key, {})
        adj = base_coef.copy()
        for i, cat in enumerate(idx_to_category):
            mult = cfg.get(cat, 1.0)
            adj[i] *= mult
        adjusted_coefs[regime_key] = adj

    regime_lookup = dict(zip(regime_df["dt"], regime_df["regime"]))
    unbuyable_map = unbuyable_map or {}

    top_per_day = []
    n_bear = 0
    n_bull = 0
    n_side = 0
    for d, X_model in X_by_date.items():
        regime = regime_lookup.get(d, "sideways")
        if regime == "bear":
            n_bear += 1
            continue
        coef = adjusted_coefs.get(regime, base_coef)
        pred = X_model.values @ coef + intercept
        day_df = factor_df[factor_df["dt"] == d].copy()
        day_df["predicted_future_return"] = pred

        # 涨跌停过滤
        exclude = unbuyable_map.get(d, set())
        if exclude:
            day_excl = day_df[~day_df["代码"].astype(str).isin(exclude)]
            if len(day_excl) > 0:
                day_df = day_excl
        if len(day_df) == 0:
            continue

        # vol 惩罚
        if vol_lambda > 0 and vol_df is not None:
            day_vol = vol_df[vol_df["dt"] == d][["代码", "vol_20d"]]
            day_df = day_df.merge(day_vol, on="代码", how="left")
            day_df["vol_20d"] = day_df["vol_20d"].fillna(0.0)
            day_df["predicted_future_return"] -= vol_lambda * day_df["vol_20d"]
            day_df = day_df.drop(columns=["vol_20d"])

        day_df = day_df.sort_values("predicted_future_return", ascending=False).head(top_k)
        top_per_day.append(day_df)
        if regime == "bull":
            n_bull += 1
        else:
            n_side += 1

    if not top_per_day:
        return None, {"total_return_net": 0, "min_daily": 0, "calmar": 0}, {"bear": n_bear, "bull": n_bull, "sideways": n_side}

    combined = pd.concat(top_per_day, ignore_index=True)
    if ret_nd is not None and not ret_nd.empty:
        combined = combined.drop(columns=["future_return"], errors="ignore")
        combined = combined.merge(ret_nd, on=["dt", "代码"], how="left")
        combined = combined.rename(columns={"future_return_nd": "future_return"})

    exclude_last_n = future_days if future_days >= 1 else None
    metrics = _compute_metrics(combined, top_k, exclude_last_n=exclude_last_n)
    return combined, metrics, {"bear": n_bear, "bull": n_bull, "sideways": n_side}

print("core functions loaded")


def main():
    parser = argparse.ArgumentParser(description="Regime-aware 参数回测框架")
    parser.add_argument("--last-months", type=float, default=6, help="回测最近 N 个月")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--vol-lambda", type=float, default=0.0)
    parser.add_argument("--future-days", type=int, default=1)
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()

    cache_dir = args.cache_dir or os.path.join(BASE_DIR, "factor_cache")
    data_csv = stock_data_path(BASE_DIR)

    print("=" * 70)
    print("Regime-aware 参数回测")
    print("=" * 70)

    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    factor_df = load_factor_values(cache_dir)
    factor_df["dt"] = pd.to_datetime(factor_df["dt"])
    print(f"  因子值: {factor_df.shape[0]} 行")

    unique_dates = sorted(factor_df["dt"].dropna().unique())
    if args.start_date and args.end_date:
        start_ts = pd.Timestamp(args.start_date)
        end_ts = pd.Timestamp(args.end_date)
        dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        time_desc = f"{start_ts.date()} ~ {end_ts.date()} 共{len(dates_to_use)}天"
    else:
        cutoff = pd.Timestamp(unique_dates[-1]) - pd.DateOffset(months=args.last_months)
        dates_to_use = [d for d in unique_dates if pd.Timestamp(d) >= cutoff]
        if unique_dates and (not dates_to_use or dates_to_use[-1] != unique_dates[-1]):
            dates_to_use = sorted(set(dates_to_use) | {unique_dates[-1]})
        time_desc = f"最近{args.last_months}个月共{len(dates_to_use)}天"
    print(f"  回测区间: {time_desc}")

    # 2. 构建 predict_fn
    print("\n[2/4] 构建预测器...")
    scaling_params = load_scaling_params(cache_dir)
    linear_params = load_linear_weights(cache_dir)
    scale_per_stock = None
    if linear_params.get("scale_mode") == "per_stock":
        try:
            scale_per_stock = load_scaling_params_per_stock(cache_dir)
        except FileNotFoundError:
            pass
    name_map = load_alpha_names(cache_dir)
    predict_fn, _ = build_linear_predictor(
        scaling_params, linear_params, scale_per_stock,
        rolling_history_df=factor_df, name_map=name_map,
    )
    print(f"  截距: {linear_params['intercept']:.6f}, 系数: {len(predict_fn.coef)} 个")

    # 3. 加载 regime 和 category
    regime_df = load_regime_data(cache_dir)
    category_map = load_category_map(cache_dir)
    if regime_df is None or not category_map:
        print("  ⚠️ 缺少 regime 或 category 数据，请先运行 regime_detector.py 和 build_factor_category_map.py")
        return
    print(f"  regime: {len(regime_df)} 天, category: {len(category_map)} 因子")

    # 4. 预计算标准化特征（只算一次）
    print("\n[3/4] 预计算标准化特征...")
    X_by_date = precompute_features(factor_df, predict_fn, dates_to_use)
    print(f"  已预计算 {len(X_by_date)} 天的特征矩阵")

    # vol_df
    vol_df = None
    if "future_return" in factor_df.columns:
        vol_df = factor_df[["dt", "代码", "future_return"]].copy()
        vol_df = vol_df.sort_values(["代码", "dt"])
        vol_df["vol_20d"] = vol_df.groupby("代码")["future_return"].transform(
            lambda x: x.rolling(20, min_periods=2).std()
        )

    # ret_nd
    ret_nd = None
    if args.future_days > 1:
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
        except Exception:
            pass

    # unbuyable
    from factor_gen.factor_predict import load_unbuyable_stocks, FILTER_UNBUYABLE
    unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}

    # 5. 回测所有配置
    print("\n[4/4] 回测参数组合...")
    results = []

    # 基线：普通模式（无 regime）
    print("  测试基线: plain (无 regime)...")
    plain_regime = regime_df.copy()
    plain_regime["regime"] = "sideways"  # 全部 sideways = 不跳过、不调整
    _, m, s = predict_with_config(
        X_by_date, factor_df, predict_fn, name_map, category_map,
        plain_regime, {"bull": {}, "sideways": {}},
        top_k=args.top, vol_lambda=args.vol_lambda, vol_df=vol_df,
        unbuyable_map=unbuyable_map, ret_nd=ret_nd, future_days=args.future_days,
    )
    results.append({
        "config": "plain", "threshold": "-",
        "return": m["total_return_net"], "sharpe": 0, "max_dd": 0, "calmar": m["calmar"],
        "bear": 0, "bull": 0, "sideways": s["sideways"],
    })

    # 遍历权重配置 × 阈值配置
    for wname, wcfg in WEIGHT_CONFIGS.items():
        for tname, tcfg in THRESHOLD_CONFIGS.items():
            label = f"{wname}+{tname}"
            print(f"  测试: {label}...")
            regime_recomputed = recompute_regime(regime_df, tcfg)
            _, m, s = predict_with_config(
                X_by_date, factor_df, predict_fn, name_map, category_map,
                regime_recomputed, wcfg,
                top_k=args.top, vol_lambda=args.vol_lambda, vol_df=vol_df,
                unbuyable_map=unbuyable_map, ret_nd=ret_nd, future_days=args.future_days,
            )
            # 计算 sharpe
            if m["total_return_net"] != 0 or m["min_daily"] != 0:
                # 简化 sharpe：用 calmar 和 return 估算
                sharpe_est = m["total_return_net"] / max(abs(m["min_daily"]), 0.001) * 0.3
            else:
                sharpe_est = 0
            results.append({
                "config": wname, "threshold": tname,
                "return": m["total_return_net"], "sharpe": sharpe_est,
                "max_dd": -m["min_daily"], "calmar": m["calmar"],
                "bear": s["bear"], "bull": s["bull"], "sideways": s["sideways"],
            })

    # 输出结果表
    print("\n" + "=" * 90)
    print("回测结果对比")
    print("=" * 90)
    print(f"{'配置':<18} {'阈值':<14} {'累计收益':>10} {'最大回撤':>10} {'卡玛':>8} {'bear':>5} {'bull':>5} {'side':>5}")
    print("-" * 90)
    for r in results:
        print(f"{r['config']:<18} {r['threshold']:<14} {r['return']:>9.2%} {r['max_dd']:>9.2%} {r['calmar']:>8.3f} {r['bear']:>5} {r['bull']:>5} {r['sideways']:>5}")
    print("=" * 90)

    # 找最优
    best = max(results[1:], key=lambda x: x["calmar"] if np.isfinite(x["calmar"]) else -999)
    print(f"\n最优配置（卡玛最高）: {best['config']} + {best['threshold']}")
    print(f"  累计收益: {best['return']:.2%}, 最大回撤: {best['max_dd']:.2%}, 卡玛: {best['calmar']:.3f}")

    # 保存结果
    out_path = os.path.join(BASE_DIR, "data", "regime_backtest_results.csv")
    pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
