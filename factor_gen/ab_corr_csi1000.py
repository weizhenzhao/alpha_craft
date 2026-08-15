#!/usr/bin/env python3
"""A/B 对比 max_corr 阈值对 csi1000 选股收益的影响（2025-01 至今）。
向量化 RankIC，复用 rolling_train 的 lifecycle 状态 + train_cohort。
按日取 predicted_future_return 排名前 N 等权，用 future_return 计算组合收益。
"""
import os, sys, json, time
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from factor_gen.rolling_train import (
    load_parquet, alpha_cols, excluded_alpha_cols,
    compute_lifecycle_status, train_cohort, DEFAULT_GLOBAL_COLS,
)

UNIVERSE = "csi1000"
START = "2025-01-01"
END = "2026-08-13"
RETRAIN_FREQ = 5
SCREEN_WIN = 60
TRAIN_WIN = 250
IC_THR = 0.02
LIFE_WIN, LIFE_KTHR, LIFE_DUR = 60, 1.5, 20
TOP_N = 20


def compute_daily_rankic_fast(df, acols):
    """向量化逐日 Spearman RankIC：一次 groupby rank 全部因子，再按日 Pearson。
    rank → 标准化 → 乘积按日均值 = 日内 Pearson(ranks)。"""
    sub = df[["dt", "代码", "future_return"] + acols].copy()
    valid = sub["future_return"].notna()
    sub = sub[valid].copy()
    g = sub.groupby("dt")
    # rank future_return per day
    rr = g["future_return"].rank()
    rr_m = g["future_return"].rank().groupby(sub["dt"]).transform("mean")
    rr_s = g["future_return"].rank().groupby(sub["dt"]).transform("std").replace(0, np.nan)
    rr_z = (rr - rr_m) / rr_s
    out = {}
    for c in acols:
        rf = sub.groupby("dt")[c].rank()
        rf_m = rf.groupby(sub["dt"]).transform("mean")
        rf_s = rf.groupby(sub["dt"]).transform("std").replace(0, np.nan)
        rf_z = (rf - rf_m) / rf_s
        corr = (rf_z * rr_z).groupby(sub["dt"]).transform("mean")
        out[c] = corr.groupby(sub["dt"]).mean()
    return out


def predict_day(df, cohort, d):
    sel = cohort["model_feature_columns"]
    gparams = cohort.get("global_scale_columns") or {}
    idx = df.index[df["dt"] == d].values
    sub = df.loc[idx, ["dt", "代码", "future_return"] + sel].copy()
    for c in sel:
        if c in gparams:
            m = gparams[c]["mean"]; s = gparams[c]["std"]
            sub[c] = (sub[c] - m) / s
        else:
            m = sub.groupby("dt")[c].transform("mean")
            s = sub.groupby("dt")[c].transform("std").replace(0, np.nan).fillna(1)
            sub[c] = (sub[c] - m) / s
    X = sub[sel].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-5, 5).values
    pred = X @ np.array(cohort["coef"]) + cohort["intercept"]
    return sub["代码"].values, pred, sub["future_return"].values


def run(max_corr, df, acols, dates, life_status, global_cols):
    start_ts = pd.Timestamp(START)
    start_i = next(i for i, d in enumerate(dates) if d >= start_ts)
    retrain_is = list(range(start_i, len(dates), RETRAIN_FREQ))
    cohorts = {}
    for ti in retrain_is:
        T = dates[ti]
        c = train_cohort(df, acols, T, dates, SCREEN_WIN, TRAIN_WIN, IC_THR, global_cols,
                        screen_mode="lifecycle", life_status=life_status,
                        life_win=LIFE_WIN, life_kthr=LIFE_KTHR, life_dur=LIFE_DUR,
                        max_corr=max_corr)
        cohorts[T] = c
    daily_ret = {}
    nfac_by_cohort = []
    for ti in retrain_is:
        T = dates[ti]
        pred_hi = min(ti + RETRAIN_FREQ, len(dates)) - 1
        cohort = cohorts[T]
        nfac_by_cohort.append((T, cohort["n_factors"]))
        for di in range(ti, pred_hi + 1):
            d = dates[di]
            if d > pd.Timestamp(END):
                break
            codes, pred, y = predict_day(df, cohort, d)
            v = ~np.isnan(y) & ~np.isnan(pred)
            if v.sum() < TOP_N:
                continue
            pred_v, y_v = pred[v], y[v]
            order = np.argsort(-pred_v)
            daily_ret[d] = float(np.mean(y_v[order[:TOP_N]]))
    s = pd.Series(daily_ret).sort_index()
    return s, nfac_by_cohort


def report(name, s, nfac):
    cum = (1 + s).cumprod() - 1
    print(f"\n===== {name} =====")
    print(f"交易日数: {len(s)}, 累计收益: {cum.iloc[-1]*100:.2f}%, 年化(252): {((1+cum.iloc[-1])**(252/len(s))-1)*100:.2f}%")
    print(f"日均收益: {s.mean()*100:.4f}%, 夏普(日): {s.mean()/s.std()*np.sqrt(252):.2f}")
    print(f"入选因子数: min={min(n for _,n in nfac)} max={max(n for _,n in nfac)} mean={np.mean([n for _,n in nfac]):.1f}")
    print("逐月收益:")
    for (y, mo), grp in s.groupby([s.index.year, s.index.month]):
        mret = (np.prod(1 + grp) - 1) * 100
        print(f"  {y}-{mo:02d}  {mret:+.2f}%  (n={len(grp)})")


def main():
    t0 = time.time()
    try:
        from jq_common import universe_factor_paths
        fp = universe_factor_paths(UNIVERSE)
        cache_dir = fp["cache_dir"] if fp else os.path.join(BASE, f"factor_cache_{UNIVERSE}")
    except ImportError:
        cache_dir = os.path.join(BASE, f"factor_cache_{UNIVERSE}")
    df = load_parquet(cache_dir)
    acols = alpha_cols(df)
    drop = excluded_alpha_cols(cache_dir, acols)
    if drop:
        acols = [c for c in acols if c not in drop]
    dates = sorted(df["dt"].unique())
    global_cols = list(DEFAULT_GLOBAL_COLS)
    print(f"[{UNIVERSE}] {len(acols)} 因子, {len(dates)} 交易日. 预计算逐日 RankIC...", flush=True)
    ic_by_factor = compute_daily_rankic_fast(df, acols)
    print(f"  RankIC done in {time.time()-t0:.1f}s. 计算生命周期状态...", flush=True)
    life_status = {c: compute_lifecycle_status(ic_by_factor[c], LIFE_WIN, LIFE_KTHR, LIFE_DUR)
                   for c in acols}
    print(f"  lifecycle done in {time.time()-t0:.1f}s.", flush=True)

    results = {}
    for mc in [0.5, 0.7, 1.0]:
        label = f"max_corr={mc}" + (" (当前)" if mc == 0.5 else (" (无过滤)" if mc == 1.0 else " (放宽)"))
        s, nfac = run(mc, df, acols, dates, life_status, global_cols)
        results[mc] = (s, nfac)
        report(label, s, nfac)
        print(f"  [完成 {label}, 累计 {time.time()-t0:.1f}s]", flush=True)

    print("\n===== 逐月收益横向对比 (top20 等权) =====")
    print(f"{'月份':<10}{'corr=0.5':>12}{'corr=0.7':>12}{'corr=1.0':>12}")
    all_months = sorted(set((d.year, d.month) for d in dates if d >= pd.Timestamp(START) and d <= pd.Timestamp(END)))
    for y, mo in all_months:
        vals = []
        for mc in [0.5, 0.7, 1.0]:
            s = results[mc][0]
            grp = s[(s.index.year == y) & (s.index.month == mo)]
            vals.append((np.prod(1 + grp) - 1) * 100 if len(grp) else float('nan'))
        print(f"{y}-{mo:02d}    {vals[0]:+.2f}%   {vals[1]:+.2f}%   {vals[2]:+.2f}%")


if __name__ == "__main__":
    main()
