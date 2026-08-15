#!/usr/bin/env python3
"""不同持仓周期下线性模型的收益与因子 IC/IR 评估。

方法（已确认）：
- 特征: factor_cache_<u>/factor_values.parquet 中已中性化的 135 个 alpha
- 标签: 原始 N 日未来收益 close(t+N)/close(t)-1（不做指数残差化）
- 训练 2020-2024 / 测试 2025-2026(至最新交易日)
- 持仓口径: 非重叠 N 日持有，每 N 日调仓一次买当日预测 top5
- 标准化: 按日横截面 z-score(std 下限 0.01)，无未来信息
- 拟合: OLS(normal equations + 小 ridge)
- IC/IR: 融合因子与单因子对 N 日收益的日均横截面 Spearman; IR=mean/std
"""
import os, sys, json, argparse
import numpy as np
import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = _SCRIPT_DIR
for _up in range(5):
    if os.path.isdir(os.path.join(_BASE_DIR, "factor_gen")):
        break
    _p = os.path.dirname(_BASE_DIR)
    if _p == _BASE_DIR:
        break
    _BASE_DIR = _p
for _p in (_BASE_DIR, os.path.join(_BASE_DIR, "factor_gen"), os.path.join(_BASE_DIR, "data_daily")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
try:
    from jq_common import universe_factor_paths
except ImportError:
    universe_factor_paths = None

STD_FLOOR = 0.01
RIDGE = 1e-6
TOP_K = 5
COMMISSION, TRANSFER, STAMP = 0.0003, 0.00001, 0.0005
BUY_COST = COMMISSION + TRANSFER
SELL_COST = COMMISSION + TRANSFER + STAMP


def load_factors(cache_dir):
    pq = os.path.join(cache_dir, "factor_values.parquet")
    cv = os.path.join(cache_dir, "factor_values.csv")
    if os.path.exists(pq):
        df = pd.read_parquet(pq)
    elif os.path.exists(cv):
        df = pd.read_csv(cv, encoding="utf-8-sig", low_memory=False)
    else:
        raise FileNotFoundError(cache_dir)
    df["dt"] = pd.to_datetime(df["dt"]).dt.normalize()
    df["代码"] = df["代码"].astype(str)
    ac = [c for c in df.columns if c.startswith("alpha_") and c[6:].isdigit()]
    return df[["dt", "代码"] + ac], ac


def future_return_n(panel_csv, n):
    df = pd.read_csv(panel_csv, encoding="utf-8-sig", low_memory=False,
                     usecols=["dt", "代码", "简称", "收盘价(元)"])
    df["dt"] = pd.to_datetime(df["dt"]).dt.normalize()
    df["代码"] = df["代码"].astype(str)
    df = df.sort_values(["代码", "dt"])
    df["fr_n"] = df.groupby("代码")["收盘价(元)"].transform(lambda x: x.shift(-n) / x - 1)
    return df[["dt", "代码", "简称", "fr_n"]].dropna(subset=["fr_n"])


def zscore_cross_section(df, alpha_cols):
    g = df.groupby("dt")[alpha_cols]
    mean = g.transform("mean")
    std = g.transform("std").replace(0, np.nan)
    std = std.where(std >= STD_FLOOR, STD_FLOOR)
    z = (df[alpha_cols] - mean) / std
    return z.fillna(0).values.astype(np.float64)


def fit_ols(X, y, ridge=RIDGE):
    d = X.shape[1]
    XtX = X.T @ X
    XtX = XtX + ridge * np.eye(d)
    Xty = X.T @ y
    coef = np.linalg.solve(XtX, Xty)
    return coef


def load_predict_model(cache_dir):
    """加载 factor_cache_<u>/linear_weights.json，复用 predict 流水线的 coef。"""
    import json
    p = os.path.join(cache_dir, "linear_weights.json")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    d = json.load(open(p, encoding="utf-8"))
    coef = np.asarray(d.get("coef") or [], dtype=np.float64)
    intercept = float(d.get("intercept") or 0.0)
    model_cols = list(d.get("model_feature_columns") or [])
    gs = d.get("global_scale_columns") or {}
    return {
        "coef": coef, "intercept": intercept,
        "model_cols": model_cols,
        "global_scale": {c: (float(v["mean"]), float(v["std"])) for c, v in gs.items()},
    }


def prepare_predict_features(df, alpha_cols, pm):
    """复刻 factor_predict.build_linear_predictor 的 prepare（daily_cross_section）。
    - global_scale_columns: 用训练集全局 mean/std
    - 其余: 按日横截面 z-score（std floor 与 predict 一致：min(0.01, s) 后 max(s, floor) ≈ 不上调）
    - clip [-5, 5]，fillna 0
    返回与 pm['coef'] 列顺序对齐的 ndarray。
    """
    model_cols = pm["model_cols"] or alpha_cols
    coef_cols = [c for c in model_cols if c in alpha_cols]
    X = df[alpha_cols].astype(float).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    gs = pm["global_scale"]
    for c in alpha_cols:
        if c in gs:
            m, s = gs[c]
            if not np.isfinite(m):
                m = 0.0
            if not np.isfinite(s) or s == 0:
                s = 1.0
            X[c] = (X[c] - m) / s
    daily_cols = [c for c in alpha_cols if c not in gs and c in coef_cols]
    STD_FLOOR_MIN = 1e-12
    STD_FLOOR_MAX = 0.01
    for dt, group in df.groupby("dt"):
        idx = group.index
        if not daily_cols:
            continue
        Xs = X.loc[idx, daily_cols]
        for c in daily_cols:
            m = Xs[c].mean()
            s = Xs[c].std()
            if not np.isfinite(m):
                m = 0.0
            if not np.isfinite(s) or s == 0:
                s = 1.0
            s = float(s)
            std_floor = max(STD_FLOOR_MIN, min(STD_FLOOR_MAX, s))
            s = max(s, std_floor)
            X.loc[idx, c] = (Xs[c] - m) / s
    X = X.fillna(0).clip(-5.0, 5.0)
    return X[coef_cols].values.astype(np.float64), coef_cols


def spearman_per_day(df_pred, val_col="fused", ret_col="fr_n"):
    ics = []
    for dt, g in df_pred.groupby("dt"):
        if len(g) < 5:
            continue
        ic = g[val_col].corr(g[ret_col], method="spearman")
        if np.isfinite(ic):
            ics.append((dt, ic))
    return ics


def eval_period(fv, ac, fr, train_before, test_start, n, predict_model=None):
    m = fv.merge(fr, on=["dt", "代码"], how="inner")
    m = m.dropna(subset=["fr_n"])
    train = m[m["dt"] < train_before]
    test = m[(m["dt"] >= test_start)]
    if len(test) < 100:
        return None
    if predict_model is not None:
        Xte, coef_cols = prepare_predict_features(test, ac, predict_model)
        coef = predict_model["coef"]
        # 对齐 coef 与 coef_cols 顺序
        if len(coef) != len(coef_cols):
            raise ValueError(f"predict model coef 长度 {len(coef)} != 特征列 {len(coef_cols)}")
        test = test.copy()
        test["fused"] = Xte @ coef + predict_model["intercept"]
    else:
        if len(train) < 1000:
            return None
        Xtr = zscore_cross_section(train, ac)
        ytr = train["fr_n"].values.astype(np.float64)
        coef = fit_ols(Xtr, ytr)
        Xte = zscore_cross_section(test, ac)
        test = test.copy()
        test["fused"] = Xte @ coef
    # 融合因子 IC/IR
    ics = spearman_per_day(test, "fused", "fr_n")
    fused_ic = float(np.mean([x[1] for x in ics])) if ics else np.nan
    if ics and len(ics) > 1:
        fused_ir = float(fused_ic / np.std([x[1] for x in ics]))
    else:
        fused_ir = np.nan
    # 单因子 IC/IR
    fac_ic = {}
    for c in ac:
        cc = test.groupby("dt")[c].corr(test["fr_n"], method="spearman")
        cc = cc.dropna()
        if len(cc) < 2:
            continue
        fac_ic[c] = (float(cc.mean()), float(cc.mean() / cc.std()) if cc.std() > 0 else 0.0)
    # 非重叠 N 日持有
    test_dates = sorted(test["dt"].unique())
    reb_dates = test_dates[::n]
    per_ret = []
    picks = []
    for t in reb_dates:
        day = test[test["dt"] == t]
        if len(day) < TOP_K:
            continue
        top = day.nlargest(TOP_K, "fused").sort_values("fused", ascending=False)
        r = float(top["fr_n"].mean())
        if np.isfinite(r):
            per_ret.append((t, r))
            for rank, (_, row) in enumerate(top.iterrows(), start=1):
                picks.append({
                    "N": n,
                    "rebalance_date": pd.Timestamp(t).date(),
                    "rank": rank,
                    "代码": row["代码"],
                    "简称": row.get("简称", ""),
                    "fused": float(row["fused"]),
                    "fr_n": float(row["fr_n"]),
                })
    if not per_ret:
        return None
    dates = [x[0] for x in per_ret]
    rets = np.array([x[1] for x in per_ret], dtype=float)
    net = rets - (BUY_COST + SELL_COST)  # 每期全换手
    span_days = (test_dates[-1] - test_dates[0]).days
    n_per = len(rets)
    cum = float(np.prod(1 + rets) - 1)
    cum_net = float(np.prod(1 + net) - 1)
    ann = (1 + cum) ** (252.0 / span_days) - 1 if span_days > 0 else np.nan
    ann_net = (1 + cum_net) ** (252.0 / span_days) - 1 if span_days > 0 else np.nan
    mean_p, std_p = float(rets.mean()), float(rets.std())
    sharpe = (mean_p / std_p) * np.sqrt(252.0 / n) if std_p > 0 else 0.0
    sharpe_net = ((net.mean() / net.std()) * np.sqrt(252.0 / n)) if net.std() > 0 else 0.0
    wealth = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(wealth)
    dd = (peak - wealth) / peak
    max_dd = float(dd.max()) if len(dd) else 0.0
    calmar = (ann / max_dd) if max_dd > 0 else (ann if ann <= 0 else np.inf)
    win = float((rets > 0).mean())
    return {
        "N": n, "n_periods": n_per, "span_days": span_days,
        "total_return": cum, "annualized": ann, "sharpe": sharpe,
        "max_dd": max_dd, "calmar": calmar, "win_rate": win,
        "fused_IC": fused_ic, "fused_IR": fused_ir,
        "total_return_net": cum_net, "annualized_net": ann_net, "sharpe_net": sharpe_net,
        "fac_ic": fac_ic, "per_ret": per_ret, "picks": picks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", required=True)
    ap.add_argument("--periods", default="1,2,3,5")
    ap.add_argument("--train-before", default="2025-01-01")
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--panel-csv", default=None)
    ap.add_argument("--use-predict-model", action="store_true",
                    help="直接加载 factor_cache_<u>/linear_weights.json 复用 predict 流水线的 coef，不再内部训练 OLS")
    args = ap.parse_args()
    u = args.universe
    fp = universe_factor_paths(u) if universe_factor_paths else None
    cache_dir = args.cache_dir or (fp["cache_dir"] if fp else os.path.join(_BASE_DIR, "factor_cache"))
    panel_csv = args.panel_csv or os.path.join(_BASE_DIR, "data", f"{u}_jq", f"{u}_jq_stock_daily.csv")
    print(f"=== {u}  cache={cache_dir}  panel={panel_csv} ===")
    fv, ac = load_factors(cache_dir)
    print(f"  因子值: {len(fv)} 行, {len(ac)} 个 alpha")
    predict_model = None
    if args.use_predict_model:
        predict_model = load_predict_model(cache_dir)
        print(f"  [use-predict-model] 已加载 linear_weights.json: "
              f"coef={len(predict_model['coef'])}, intercept={predict_model['intercept']:.6e}, "
              f"global_scale={list(predict_model['global_scale'].keys())}")
    periods = [int(x) for x in args.periods.split(",")]
    summary, fac_rows, daily_rows, pick_rows = [], [], [], []
    for n in periods:
        print(f"  --- N={n} ---")
        fr = future_return_n(panel_csv, n)
        r = eval_period(fv, ac, fr, args.train_before, args.test_start, n, predict_model=predict_model)
        if r is None:
            print(f"    N={n} 样本不足，跳过")
            continue
        s = {k: v for k, v in r.items() if k not in ("fac_ic", "per_ret", "picks")}
        summary.append(s)
        print(f"    期数={s['n_periods']} 累计={s['total_return']:.4%} 年化={s['annualized']:.4%} "
              f"夏普={s['sharpe']:.4f} 回撤={s['max_dd']:.4%} 胜率={s['win_rate']:.2%} "
              f"融合IC={s['fused_IC']:.4f} 融合IR={s['fused_IR']:.4f}")
        for fac, (ic, ir) in r["fac_ic"].items():
            fac_rows.append({"N": n, "factor": fac, "IC": ic, "IR": ir, "abs_IC": abs(ic)})
        for t, ret in r["per_ret"]:
            daily_rows.append({"N": n, "rebalance_date": pd.Timestamp(t).date(), "period_return": ret})
        pick_rows.extend(r["picks"])
    out_dir = os.path.join(_BASE_DIR, "data", "eval")
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_predict" if args.use_predict_model else ""
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, f"eval_holding_{u}{suffix}.csv"),
                                 index=False, encoding="utf-8-sig")
    pd.DataFrame(fac_rows).sort_values(["N", "abs_IC"], ascending=[True, False]).to_csv(
        os.path.join(out_dir, f"eval_holding_{u}{suffix}_factor_ic.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(daily_rows).to_csv(os.path.join(out_dir, f"eval_holding_{u}{suffix}_daily.csv"),
                                    index=False, encoding="utf-8-sig")
    pd.DataFrame(pick_rows).to_csv(os.path.join(out_dir, f"eval_holding_{u}{suffix}_picks.csv"),
                                    index=False, encoding="utf-8-sig")
    print(f"\n输出: data/eval/eval_holding_{u}{suffix}.csv / _factor_ic.csv / _daily.csv / _picks.csv")


if __name__ == "__main__":
    main()
