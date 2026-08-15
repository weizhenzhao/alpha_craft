#!/usr/bin/env python3
"""窗口长度对比回测：ADX 窗口 / ret 窗口 / vol 窗口对 regime 判定的影响。

复用 regime_backtest 的 predict_with_config，但用不同窗口重算 ADX/ret/vol 特征。
用法:
  python -m factor_gen.regime_window_compare --start-date 2025-01-01 --end-date 2026-12-31
"""
from __future__ import annotations
import os
import sys
import argparse
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "factor_gen"))

from factor_gen.regime_detector import compute_adx
from factor_gen.regime_backtest import (
    predict_with_config, precompute_features,
)
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_category_map, compute_future_return_nd, load_unbuyable_stocks,
    FILTER_UNBUYABLE, _compute_metrics,
)
from stock_data import stock_data_path


# ===== 窗口配置 =====
# 每组: (adx_window, ret_window, vol_window, bull_adx, bull_ret, crisis_vol, side_adx, side_vol)
WINDOW_CONFIGS = {
    # 当前基线
    "baseline(ADX14,ret20)":    (14, 20, 20, 25.0, 5.0, 0.80, 20.0, 0.40),
    # 只缩短 ADX
    "ADX7_ret20":               (7,  20, 20, 25.0, 5.0, 0.80, 20.0, 0.40),
    "ADX10_ret20":              (10, 20, 20, 25.0, 5.0, 0.80, 20.0, 0.40),
    # 只缩短 ret
    "ADX14_ret10":              (14, 10, 20, 25.0, 2.5, 0.80, 20.0, 0.40),
    "ADX14_ret5":               (14, 5,  20, 25.0, 1.5, 0.80, 20.0, 0.40),
    # 都缩短 + 阈值调整
    "ADX10_ret10":              (10, 10, 10, 22.0, 3.0, 0.80, 20.0, 0.40),
    "ADX7_ret10":               (7,  10, 10, 20.0, 2.5, 0.80, 18.0, 0.40),
    "ADX7_ret5":                (7,  5,  10, 20.0, 1.5, 0.80, 18.0, 0.40),
}

WEIGHT_CURRENT = {
    "bull":     {"momentum": 1.2, "mean_reversion": 0.5},
    "sideways": {"momentum": 0.6, "mean_reversion": 1.3},
}


def build_regime_with_windows(index_csv: str, cfg: dict) -> pd.DataFrame:
    """用指定窗口重算特征并判定 regime。"""
    adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis_vol, side_adx, side_vol = cfg

    idx = pd.read_csv(index_csv)
    idx = idx.rename(columns={"trade_date": "dt", "pct_change": "ret_1d"})
    idx["dt"] = pd.to_datetime(idx["dt"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("dt").reset_index(drop=True)

    close = idx["close"].to_numpy()
    high = idx["high"].to_numpy()
    low = idx["low"].to_numpy()

    # ret 窗口
    ret = (close / np.roll(close, ret_w) - 1.0) * 100.0
    ret[:ret_w] = np.nan
    idx["ret_20d"] = ret  # 列名保持兼容 predict_with_config

    # vol 窗口
    log_rets = np.diff(np.log(close), prepend=close[0])
    vol = pd.Series(log_rets).rolling(vol_w).std().to_numpy() * np.sqrt(252) * 100
    idx["vol_20d"] = vol
    vol_p = pd.Series(vol).expanding().rank(pct=True)
    idx["vol_pctile_20d"] = vol_p.to_numpy()

    # ADX 窗口
    idx["adx_14"] = compute_adx(high, low, close, window=adx_w)

    # 判定
    adx = idx["adx_14"].to_numpy()
    ret_arr = idx["ret_20d"].to_numpy()
    vol_p_arr = idx["vol_pctile_20d"].to_numpy()

    regime = np.full(len(idx), "sideways", dtype=object)
    crisis = (vol_p_arr > crisis_vol) & (ret_arr < 0)
    regime[crisis] = "bear"
    bull = (adx > bull_adx) & (ret_arr > bull_ret) & (~crisis)
    regime[bull] = "bull"
    side = (adx < side_adx) & (vol_p_arr < side_vol) & (~crisis) & (~bull)
    regime[side] = "sideways"

    invalid = idx[["adx_14", "ret_20d", "vol_20d"]].isna().any(axis=1)
    regime = np.where(invalid, "sideways", regime)
    idx["regime"] = regime
    idx["dt"] = pd.to_datetime(idx["dt"])
    return idx[["dt", "close", "ret_20d", "vol_20d", "vol_pctile_20d", "adx_14", "regime"]]


def main():
    parser = argparse.ArgumentParser(description="窗口长度对比回测")
    parser.add_argument("--start-date", type=str, default="2025-01-01")
    parser.add_argument("--end-date", type=str, default="2026-12-31")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--vol-lambda", type=float, default=0.0)
    parser.add_argument("--future-days", type=int, default=1)
    parser.add_argument("--index", type=str, default=None)
    args = parser.parse_args()

    cache_dir = os.path.join(BASE_DIR, "factor_cache")
    data_csv = stock_data_path(BASE_DIR)
    index_csv = args.index or os.path.join(BASE_DIR, "data", "csi800_jq_index_daily.csv")

    print("=" * 90)
    print("窗口长度对比回测")
    print("=" * 90)

    # 加载数据
    print("\n[1/3] 加载数据...")
    factor_df = load_factor_values(cache_dir)
    factor_df["dt"] = pd.to_datetime(factor_df["dt"])
    unique_dates = sorted(factor_df["dt"].dropna().unique())
    start_ts = pd.Timestamp(args.start_date)
    end_ts = pd.Timestamp(args.end_date)
    dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
    print(f"  回测区间: {start_ts.date()} ~ {end_ts.date()} 共{len(dates_to_use)}天")

    # predict_fn
    print("\n[2/3] 构建预测器...")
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

    category_map = load_category_map(cache_dir)
    X_by_date = precompute_features(factor_df, predict_fn, dates_to_use)

    vol_df = None
    if "future_return" in factor_df.columns:
        vol_df = factor_df[["dt", "代码", "future_return"]].copy()
        vol_df = vol_df.sort_values(["代码", "dt"])
        vol_df["vol_20d"] = vol_df.groupby("代码")["future_return"].transform(
            lambda x: x.rolling(20, min_periods=2).std()
        )

    ret_nd = None
    if args.future_days > 1:
        try:
            ret_nd = compute_future_return_nd(data_csv, args.future_days)
        except Exception:
            pass

    unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}

    # 预生成各窗口的 regime_df
    print("\n[3/3] 生成各窗口 regime 并回测...")
    regime_by_cfg = {}
    for name, cfg in WINDOW_CONFIGS.items():
        regime_by_cfg[name] = build_regime_with_windows(index_csv, cfg)

    results = []
    for name, regime_df in regime_by_cfg.items():
        _, m, s = predict_with_config(
            X_by_date, factor_df, predict_fn, name_map, category_map,
            regime_df, WEIGHT_CURRENT,
            top_k=args.top, vol_lambda=args.vol_lambda, vol_df=vol_df,
            unbuyable_map=unbuyable_map, ret_nd=ret_nd, future_days=args.future_days,
        )
        results.append({
            "config": name,
            "return": m["total_return_net"],
            "max_dd": -m["min_daily"],
            "calmar": m["calmar"],
            "bear": s["bear"], "bull": s["bull"], "sideways": s["sideways"],
        })
        print(f"  {name:<28} ret={m['total_return_net']:>7.2%}  max_dd={-m['min_daily']:>7.2%}  "
              f"calmar={m['calmar']:>6.3f}  bear={s['bear']:>3} bull={s['bull']:>3} side={s['sideways']:>3}")

    print("\n" + "=" * 100)
    print(f"{'配置':<30} {'累计收益':>10} {'最大回撤':>10} {'卡玛':>8} {'bear':>5} {'bull':>5} {'side':>5}")
    print("-" * 100)
    for r in results:
        print(f"{r['config']:<30} {r['return']:>9.2%} {r['max_dd']:>9.2%} {r['calmar']:>8.3f} "
              f"{r['bear']:>5} {r['bull']:>5} {r['sideways']:>5}")
    print("=" * 100)

    out_path = os.path.join(BASE_DIR, "data", "regime_window_compare.csv")
    pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
