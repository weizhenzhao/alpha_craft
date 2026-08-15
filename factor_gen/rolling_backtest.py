#!/usr/bin/env python3
"""滚动训练回测：月度(20交易日)重训，因子筛选 |60日 RankIC均值|>0.02，训练窗口250天。
walk-forward：重训日 T 用 [T-250,T-1] 训练，预测 [T,T+19]，与现有固定模型对比 IC/分层收益。
用法: python3 factor_gen/rolling_backtest.py --universe csi300
"""
import os, sys, argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def load_parquet(universe):
    cache = os.path.join(BASE, f"factor_cache_{universe}")
    df = pd.read_parquet(os.path.join(cache, "factor_values.parquet"))
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["dt", "代码"]).reset_index(drop=True)
    return df, cache


def alpha_cols(df):
    return [c for c in df.columns if c.startswith("alpha_")]


def zscore_per_day(df, cols, idx):
    sub = df.loc[idx, ["dt"] + cols].copy()
    for c in cols:
        m = sub.groupby("dt")[c].transform("mean")
        s = sub.groupby("dt")[c].transform("std").replace(0, np.nan).fillna(1)
        sub[c] = (sub[c] - m) / s
    return sub[cols].fillna(0).values


def screen_factors(df, acols, screen_idx):
    """逐日 RankIC 均值，返回 {col: mean_ic}。向量化：Pearson(排名) 等价 Spearman。"""
    sub = df.loc[screen_idx, ["dt", "代码", "future_return"] + acols]
    valid = sub["future_return"].notna()
    sub = sub[valid].copy()
    dt = sub["dt"]
    rr = sub.groupby("dt")["future_return"].rank()
    rr_m = rr.groupby(dt).transform("mean")
    rr_s = rr.groupby(dt).transform("std").replace(0, np.nan)
    out = {}
    for c in acols:
        rf = sub.groupby("dt")[c].rank()
        rf_m = rf.groupby(dt).transform("mean")
        rf_s = rf.groupby(dt).transform("std").replace(0, np.nan)
        cov = ((rf - rf_m) * (rr - rr_m)).groupby(dt).transform("mean")
        corr = cov / (rf_s * rr_s)
        daily = corr.groupby(dt).mean()
        out[c] = float(daily.mean())
    return out


def day_ic(pred, y):
    p = pd.Series(pred); yv = pd.Series(y)
    if p.nunique() < 2 or yv.nunique() < 2:
        return None
    return float(p.corr(yv, method="spearman"))


def day_qspread(pred, y):
    valid = ~np.isnan(y) & ~np.isnan(pred)
    n = valid.sum()
    if n < 10:
        return None
    order = np.argsort(-pred[valid])
    q = int(n // 5)
    return float(y[valid][order[:q]].mean() - y[valid][order[-q:]].mean())


def backtest(universe, start, end, retrain_freq=20, screen_win=60, train_win=250, ic_thr=0.02):
    df, cache = load_parquet(universe)
    acols = alpha_cols(df)
    dates = sorted(df["dt"].unique())
    start_ts = pd.Timestamp(start); end_ts = pd.Timestamp(end)
    start_i = next(i for i, d in enumerate(dates) if d >= start_ts)
    retrain_is = list(range(start_i, len(dates), retrain_freq))
    retrain_is = [i for i in retrain_is if dates[i] <= end_ts]
    print(f"[{universe}] 回测 {dates[start_i].date()}~{dates[min(retrain_is[-1]+retrain_freq-1,len(dates)-1)].date()} 重训{len(retrain_is)}次")
    # 固定模型
    fixed_csv = os.path.join(BASE, "data", "predict", f"predict_{universe}_linear.csv")
    fixed_df = None
    if os.path.exists(fixed_csv):
        fixed_df = pd.read_csv(fixed_csv, usecols=["dt", "代码", "predicted_future_return", "第二天真实收益率"])
        fixed_df["dt"] = pd.to_datetime(fixed_df["dt"])
    roll_ic, roll_qs, fixed_ic, fixed_qs = {}, {}, {}, {}
    nfac = []
    for ti in retrain_is:
        T = dates[ti]
        train_lo = max(0, ti - train_win)
        screen_lo = max(0, ti - screen_win)
        train_idx = df.index[(df["dt"] >= dates[train_lo]) & (df["dt"] < T)].values
        if len(train_idx) < 1000:
            continue
        screen_idx = df.index[(df["dt"] >= dates[screen_lo]) & (df["dt"] < T)].values
        ic_means = screen_factors(df, acols, screen_idx)
        selected = [c for c in acols if abs(ic_means.get(c, 0) or 0) > ic_thr]
        if len(selected) < 3:
            selected = sorted(acols, key=lambda c: -abs(ic_means.get(c, 0) or 0))[:10]
        nfac.append(len(selected))
        Xtr = zscore_per_day(df, selected, train_idx)
        ytr = df.loc[train_idx, "future_return"].values
        m = ~np.isnan(ytr)
        Xtr, ytr = Xtr[m], ytr[m]
        Xc = np.column_stack([np.ones(len(Xtr)), Xtr])
        coef, *_ = np.linalg.lstsq(Xc, ytr, rcond=None)
        intercept = float(coef[0]); coef = coef[1:]
        pred_hi = min(ti + retrain_freq - 1, len(dates) - 1)
        for di in range(ti, pred_hi + 1):
            d = dates[di]
            if d > end_ts:
                break
            day_idx = df.index[df["dt"] == d].values
            Xd = zscore_per_day(df, selected, day_idx)
            pred = Xd @ coef + intercept
            yd = df.loc[day_idx, "future_return"].values
            v = ~np.isnan(yd) & ~np.isnan(pred)
            if v.sum() < 5:
                continue
            ic = day_ic(pred[v], yd[v])
            if ic is not None:
                roll_ic[d] = ic
                roll_qs[d] = day_qspread(pred[v], yd[v]) or 0
            # 固定模型同日
            if fixed_df is not None:
                fg = fixed_df[fixed_df["dt"] == d].dropna(subset=["predicted_future_return", "第二天真实收益率"])
                if len(fg) >= 5:
                    fic = day_ic(fg["predicted_future_return"].values, fg["第二天真实收益率"].values)
                    if fic is not None:
                        fixed_ic[d] = fic
                        fixed_qs[d] = day_qspread(fg["predicted_future_return"].values, fg["第二天真实收益率"].values) or 0
    return roll_ic, roll_qs, fixed_ic, fixed_qs, nfac, dates, retrain_is


def summarize(roll_ic, roll_qs, fixed_ic, fixed_qs, nfac, dates, retrain_is, universe):
    def stats(ic, qs):
        iv = [v for v in ic.values() if not np.isnan(v)]
        qv = [v for v in qs.values() if not np.isnan(v)]
        return {
            "n_days": len(iv),
            "ic_mean": np.mean(iv) if iv else None,
            "ic_std": np.std(iv) if iv else None,
            "ic_gt0": len([x for x in iv if x > 0]) / len(iv) if iv else None,
            "qspread_mean": np.mean(qv) if qv else None,
            "qspread_gt0": len([x for x in qv if x > 0]) / len(qv) if qv else None,
        }
    rs = stats(roll_ic, roll_qs)
    fs = stats(fixed_ic, fixed_qs)
    print(f"\n===== [{universe}] 滚动 vs 固定 对比 =====")
    print(f"{'指标':<18}{'滚动':>12}{'固定':>12}")
    print(f"{'-'*42}")
    for k in ["n_days", "ic_mean", "ic_std", "ic_gt0", "qspread_mean", "qspread_gt0"]:
        rv = rs[k]; fv = fs[k]
        rv_s = f"{rv:.4f}" if isinstance(rv, float) else str(rv)
        fv_s = f"{fv:.4f}" if isinstance(fv, float) else str(fv)
        print(f"{k:<18}{rv_s:>12}{fv_s:>12}")
    print(f"\n每次重训入选因子数: min={min(nfac)} max={max(nfac)} mean={np.mean(nfac):.1f}")
    # 逐月 IC
    print(f"\n逐月 IC 均值（滚动 / 固定）:")
    months = sorted(set((d.year, d.month) for d in roll_ic.keys()))
    for y, mo in months:
        ric = [v for d, v in roll_ic.items() if d.year == y and d.month == mo]
        fic = [v for d, v in fixed_ic.items() if d.year == y and d.month == mo]
        rm = np.mean(ric) if ric else float("nan")
        fm = np.mean(fic) if fic else float("nan")
        print(f"  {y}-{mo:02d}  滚动={rm:+.4f} (n={len(ric)})  固定={fm:+.4f} (n={len(fic)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi1000"])
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-08-12")
    ap.add_argument("--retrain-freq", type=int, default=5)
    ap.add_argument("--screen-win", type=int, default=60)
    ap.add_argument("--train-win", type=int, default=250)
    ap.add_argument("--ic-thr", type=float, default=0.02)
    args = ap.parse_args()
    roll_ic, roll_qs, fixed_ic, fixed_qs, nfac, dates, retrain_is = backtest(
        args.universe, args.start, args.end, args.retrain_freq, args.screen_win, args.train_win, args.ic_thr)
    summarize(roll_ic, roll_qs, fixed_ic, fixed_qs, nfac, dates, retrain_is, args.universe)


if __name__ == "__main__":
    main()
