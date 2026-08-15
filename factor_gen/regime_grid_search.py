#!/usr/bin/env python3
"""窗口×阈值联合网格搜索：彻底回答 regime 判定的窗口/阈值是否最优。

网格维度:
  adx_window × ret_window × bull_adx × bull_ret × crisis_vol
  (vol_window 固定 20；side_adx/side_vol 固定，因 sideways 是默认态)

用法:
  python -m factor_gen.regime_grid_search --start-date 2025-01-01 --end-date 2026-12-31
  python -m factor_gen.regime_grid_search --full   # 2023-01-01 ~ 2026-12-31 全周期
"""
from __future__ import annotations
import os
import sys
import argparse
import itertools
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "factor_gen"))

from factor_gen.regime_detector import compute_adx
from factor_gen.regime_backtest import predict_with_config, precompute_features
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_category_map, compute_future_return_nd, load_unbuyable_stocks,
    FILTER_UNBUYABLE,
)
from stock_data import stock_data_path


# ===== 网格 =====
ADX_WINDOWS = [7, 10, 14]
RET_WINDOWS = [5, 10, 20]
BULL_ADX = [20, 22, 25]
BULL_RET = [1.5, 3.0, 5.0]
CRISIS_VOL = [0.75, 0.80, 0.85]

# 固定参数
VOL_WINDOW = 20
SIDE_ADX = 20.0
SIDE_VOL = 0.40

WEIGHT_CURRENT = {
    "bull":     {"momentum": 1.2, "mean_reversion": 0.5},
    "sideways": {"momentum": 0.6, "mean_reversion": 1.3},
}


def build_regime_grid(index_csv, adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis_vol):
    idx = pd.read_csv(index_csv)
    idx = idx.rename(columns={"trade_date": "dt", "pct_change": "ret_1d"})
    idx["dt"] = pd.to_datetime(idx["dt"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("dt").reset_index(drop=True)

    close = idx["close"].to_numpy()
    high = idx["high"].to_numpy()
    low = idx["low"].to_numpy()

    ret = (close / np.roll(close, ret_w) - 1.0) * 100.0
    ret[:ret_w] = np.nan
    idx["ret_20d"] = ret

    log_rets = np.diff(np.log(close), prepend=close[0])
    vol = pd.Series(log_rets).rolling(vol_w).std().to_numpy() * np.sqrt(252) * 100
    idx["vol_20d"] = vol
    idx["vol_pctile_20d"] = pd.Series(vol).expanding().rank(pct=True).to_numpy()

    idx["adx_14"] = compute_adx(high, low, close, window=adx_w)

    adx = idx["adx_14"].to_numpy()
    ret_arr = idx["ret_20d"].to_numpy()
    vol_p = idx["vol_pctile_20d"].to_numpy()

    regime = np.full(len(idx), "sideways", dtype=object)
    crisis = (vol_p > crisis_vol) & (ret_arr < 0)
    regime[crisis] = "bear"
    bull = (adx > bull_adx) & (ret_arr > bull_ret) & (~crisis)
    regime[bull] = "bull"
    side = (adx < SIDE_ADX) & (vol_p < SIDE_VOL) & (~crisis) & (~bull)
    regime[side] = "sideways"

    invalid = idx[["adx_14", "ret_20d", "vol_20d"]].isna().any(axis=1)
    regime = np.where(invalid, "sideways", regime)
    idx["regime"] = regime
    idx["dt"] = pd.to_datetime(idx["dt"])
    return idx[["dt", "close", "ret_20d", "vol_20d", "vol_pctile_20d", "adx_14", "regime"]]


def main():
    parser = argparse.ArgumentParser(description="窗口×阈值联合网格搜索")
    parser.add_argument("--start-date", type=str, default="2025-01-01")
    parser.add_argument("--end-date", type=str, default="2026-12-31")
    parser.add_argument("--full", action="store_true", help="全周期 2023-01-01 ~ 2026-12-31")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--vol-lambda", type=float, default=0.0)
    parser.add_argument("--future-days", type=int, default=1)
    parser.add_argument("--index", type=str, default=None)
    args = parser.parse_args()

    if args.full:
        args.start_date = "2023-01-01"
        args.end_date = "2026-12-31"

    cache_dir = os.path.join(BASE_DIR, "factor_cache")
    data_csv = stock_data_path(BASE_DIR)
    index_csv = args.index or os.path.join(BASE_DIR, "data", "csi800_jq_index_daily.csv")

    grid = list(itertools.product(ADX_WINDOWS, RET_WINDOWS, BULL_ADX, BULL_RET, CRISIS_VOL))
    print("=" * 90)
    print(f"窗口×阈值联合网格搜索: {len(grid)} 组组合")
    print(f"  ADX窗口{ADX_WINDOWS} × ret窗口{RET_WINDOWS} × bull_ADX{BULL_ADX} × bull_ret{BULL_RET} × crisis_vol{CRISIS_VOL}")
    print(f"  区间: {args.start_date} ~ {args.end_date}")
    print("=" * 90)

    # 加载数据
    print("\n[1/3] 加载数据...")
    factor_df = load_factor_values(cache_dir)
    factor_df["dt"] = pd.to_datetime(factor_df["dt"])
    unique_dates = sorted(factor_df["dt"].dropna().unique())
    start_ts = pd.Timestamp(args.start_date)
    end_ts = pd.Timestamp(args.end_date)
    dates_to_use = [d for d in unique_dates if start_ts <= pd.Timestamp(d) <= end_ts]
    print(f"  回测区间共{len(dates_to_use)}天")

    print("\n[2/3] 构建预测器并预计算特征...")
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

    # 网格搜索
    print(f"\n[3/3] 跑 {len(grid)} 组网格...")
    results = []
    t0 = time.time()
    for i, (adx_w, ret_w, bull_adx, bull_ret, crisis_v) in enumerate(grid):
        regime_df = build_regime_grid(index_csv, adx_w, ret_w, VOL_WINDOW,
                                       bull_adx, bull_ret, crisis_v)
        _, m, s = predict_with_config(
            X_by_date, factor_df, predict_fn, name_map, category_map,
            regime_df, WEIGHT_CURRENT,
            top_k=args.top, vol_lambda=args.vol_lambda, vol_df=vol_df,
            unbuyable_map=unbuyable_map, ret_nd=ret_nd, future_days=args.future_days,
        )
        results.append({
            "adx_w": adx_w, "ret_w": ret_w, "bull_adx": bull_adx,
            "bull_ret": bull_ret, "crisis_vol": crisis_v,
            "return": m["total_return_net"], "max_dd": -m["min_daily"],
            "calmar": m["calmar"],
            "bear": s["bear"], "bull": s["bull"], "sideways": s["sideways"],
        })
        if (i + 1) % 10 == 0 or i == len(grid) - 1:
            elapsed = time.time() - t0
            print(f"  进度 {i+1}/{len(grid)} ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    print(f"  完成, 总耗时 {elapsed:.0f}s, 平均 {elapsed/len(grid):.1f}s/组")

    # 结果表
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values("calmar", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 110)
    print(f"{'排名':<4} {'adx_w':>5} {'ret_w':>5} {'bull_adx':>8} {'bull_ret':>8} {'crisis':>6} "
          f"{'收益':>8} {'回撤':>8} {'卡玛':>7} {'bear':>5} {'bull':>5} {'side':>5}")
    print("-" * 110)
    for i, r in res_df.head(15).iterrows():
        print(f"{i:<4} {r['adx_w']:>5} {r['ret_w']:>5} {r['bull_adx']:>8} {r['bull_ret']:>8} "
              f"{r['crisis_vol']:>6.2f} {r['return']:>7.2%} {r['max_dd']:>7.2%} "
              f"{r['calmar']:>7.3f} {r['bear']:>5} {r['bull']:>5} {r['sideways']:>5}")
    print("=" * 110)

    # baseline 对比
    base = res_df[(res_df['adx_w']==14) & (res_df['ret_w']==20) &
                  (res_df['bull_adx']==25) & (res_df['bull_ret']==5.0) &
                  (res_df['crisis_vol']==0.80)]
    if not base.empty:
        base_rank = base.index[0]
        print(f"\n当前 baseline (ADX14/ret20/ADX25/ret5%/crisis0.80) 排名: {base_rank+1}/{len(res_df)}")
        print(f"  卡玛={base.iloc[0]['calmar']:.3f}, 收益={base.iloc[0]['return']:.2%}")

    # 最优组合
    best = res_df.iloc[0]
    print(f"\n最优组合: ADX({best['adx_w']})/ret({best['ret_w']})/bull_ADX={best['bull_adx']}/bull_ret={best['bull_ret']}%/crisis={best['crisis_vol']:.2f}")
    print(f"  收益={best['return']:.2%}, 回撤={best['max_dd']:.2%}, 卡玛={best['calmar']:.3f}")

    # 保存
    out_path = os.path.join(BASE_DIR, "data", "regime_grid_search.csv")
    res_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n完整结果已保存: {out_path}")

    # 按窗口维度聚合
    print("\n=== 按维度聚合（卡玛均值）===")
    for dim in ["adx_w", "ret_w", "bull_adx", "bull_ret", "crisis_vol"]:
        agg = res_df.groupby(dim)["calmar"].agg(["mean", "max", "count"]).round(3)
        print(f"\n{dim}:")
        print(agg.to_string())


if __name__ == "__main__":
    main()
