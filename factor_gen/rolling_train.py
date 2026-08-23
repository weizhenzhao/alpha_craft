#!/usr/bin/env python3
"""滚动训练（生产）：周度(5交易日)重训，因子筛选用生命周期 healthy 状态（回退 |60日 RankIC均值|>0.02）。
生命周期/IC 入选后，按训练窗日均横截面 Spearman |corr| 贪心去冗余。
默认线性回归，写入 factor_cache_<universe>/rolling_weights.json。
--model xgb 时只换拟合器（XGBRegressor，目标 future_return），筛选/标准化不变，写入 rolling_weights_xgb.json + rolling_xgb/*.json。
训练窗口默认 250 个交易日，可用 --train-win / ROLLING_TRAIN_WIN 改成 500 等。
重训日 T = 预测日（信号日），训练用 [T-train_win, T-1]，预测 T，无未来信息。

用法:
  python3 factor_gen/rolling_train.py --universe csi300 --workers 4
  python3 factor_gen/rolling_train.py --universe csi300 --train-win 500
  python3 factor_gen/rolling_train.py --universe csi300 --all --start 2025-01-01 --workers 4 --model linear
"""
import os, sys, json, argparse

# 子进程 import 本模块时 BLAS 必须为 1，避免 4 进程 × 4 线程把 8GB 打满。
# 主进程 RankIC 用 --workers 个进程；可用 ROLLING_TRAIN_THREADS 覆盖 BLAS。
_DEFAULT_WORKERS = 4


def _apply_thread_limit(n: int) -> None:
    n = max(1, int(n))
    s = str(n)
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = s
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(n)
    except Exception:
        pass


_apply_thread_limit(int(os.environ.get("ROLLING_TRAIN_THREADS", "1")))

import numpy as np
import pandas as pd
from multiprocessing import get_context
from threading import BoundedSemaphore

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

try:
    from jq_common import universe_factor_paths
except ImportError:
    universe_factor_paths = None

# 全局标准化列：用训练窗口全样本 mean/std。指数残差b1 已从模型中剔除，默认不再需要全局列。
DEFAULT_GLOBAL_COLS = []
# 不参与滚动筛选/训练的表达式名（列仍可留在 parquet，只是不进模型）
EXCLUDED_EXPR_NAMES = ("指数残差b1",)
# 入选因子两两日均 Spearman |corr| 须严格小于该阈值
DEFAULT_MAX_CORR = 0.6
ROLLING_WEIGHTS_LINEAR = "rolling_weights.json"
ROLLING_WEIGHTS_XGB = "rolling_weights_xgb.json"
ROLLING_XGB_RELDIR = "rolling_xgb"
XGB_DEFAULT_PARAMS = {
    "max_depth": 4,
    "n_estimators": 50,
    "learning_rate": 0.05,
    "min_child_weight": 2,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "nthread": 1,
    "random_state": 42,
    "verbosity": 0,
}


def rolling_weights_filename(model_type: str) -> str:
    return ROLLING_WEIGHTS_XGB if model_type == "xgb" else ROLLING_WEIGHTS_LINEAR


def _fit_xgb(X, y, feature_names):
    """拟合 XGBRegressor（回归 future_return），返回 (booster_json_str, feature_importance)。nthread=1。"""
    try:
        import xgboost as xgb
    except ImportError as e:
        raise ImportError("请安装 xgboost: pip install xgboost") from e
    X_df = pd.DataFrame(X, columns=feature_names)
    model = xgb.XGBRegressor(**XGB_DEFAULT_PARAMS)
    model.fit(X_df, np.asarray(y, dtype=np.float64))
    raw = model.get_booster().save_raw(raw_format="json")
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    gain = model.get_booster().get_score(importance_type="gain")
    importance = []
    for i, name in enumerate(feature_names):
        g = gain.get(name, gain.get(f"f{i}", 0.0))
        importance.append({"col": name, "gain": round(float(g or 0.0), 6)})
    importance.sort(key=lambda x: -x["gain"])
    return text, importance


def load_parquet(cache_dir):
    """只读训练需要的列（dt/代码/future_return + alpha_*），避免整表进内存。"""
    path = os.path.join(cache_dir, "factor_values.parquet")
    keep = {"dt", "代码", "future_return"}
    try:
        import pyarrow.parquet as pq
        names = pq.read_schema(path).names
        cols = [c for c in names if c in keep or (c.startswith("alpha_") and c[6:].isdigit())]
        df = pd.read_parquet(path, columns=cols)
    except Exception:
        df = pd.read_parquet(path)
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["dt", "代码"]).reset_index(drop=True)
    return df


def alpha_cols(df):
    return [c for c in df.columns if c.startswith("alpha_") and c[6:].isdigit()]


def excluded_alpha_cols(cache_dir, acols):
    """按 alpha_expressions.json 的 expression 名剔除，兼容历史固定列 alpha_134。"""
    drop = set()
    path = os.path.join(cache_dir, "alpha_expressions.json")
    if os.path.exists(path):
        try:
            exprs = json.load(open(path, encoding="utf-8"))
        except Exception:
            exprs = []
        for e in exprs:
            if (e.get("expression") or "") in EXCLUDED_EXPR_NAMES:
                idx = e.get("alpha_idx")
                if idx is not None:
                    drop.add(f"alpha_{idx}")
    if "alpha_134" in acols:
        drop.add("alpha_134")
    return {c for c in drop if c in acols}


def _split_chunks(items, n):
    n = max(1, min(int(n), len(items) or 1))
    if not items:
        return []
    k, m = divmod(len(items), n)
    chunks, i = [], 0
    for ci in range(n):
        sz = k + (1 if ci < m else 0)
        if sz:
            chunks.append(items[i:i + sz])
        i += sz
    return chunks


def _pool_init():
    """每个 RankIC/生命周期 worker：1 个 BLAS 线程。"""
    _apply_thread_limit(1)


def _rankic_cols(dt, rr, rr_mean, rr_std, col_names, X):
    """一块因子列的逐日 RankIC。X shape=(n, k)，与 dt/rr 对齐。"""
    dt_s = pd.Series(dt)
    rr_s = pd.Series(rr)
    rr_m_s = pd.Series(rr_mean)
    rr_sd = pd.Series(rr_std)
    out = {}
    for j, c in enumerate(col_names):
        rf = pd.Series(X[:, j]).groupby(dt_s).rank()
        rf_m = rf.groupby(dt_s).transform("mean")
        rf_sd = rf.groupby(dt_s).transform("std").replace(0, np.nan)
        cov = ((rf - rf_m) * (rr_s - rr_m_s)).groupby(dt_s).transform("mean")
        corr = cov / (rf_sd * rr_sd)
        out[c] = corr.groupby(dt_s).mean()
    return out


def _rankic_worker(payload):
    dt, rr, rr_mean, rr_std, col_names, X = payload
    return _rankic_cols(dt, rr, rr_mean, rr_std, col_names, X)


def _life_worker(payload):
    col, values, index, win, k_thr, dur = payload
    s = pd.Series(values, index=index)
    return col, compute_lifecycle_status(s, win, k_thr, dur)


def compute_daily_rankic(df, acols, n_workers=1):
    """逐日计算每个因子的 Spearman RankIC，返回 dict col -> Series(index=dt)。
    n_workers>1 时按因子列分块多进程（每进程只拿 1/N 列，避免整表复制）。"""
    cols = ["dt", "代码", "future_return"] + acols
    sub = df.loc[df["future_return"].notna(), cols].copy()
    g = sub.groupby("dt")
    sub["rr"] = g["future_return"].rank()
    rr_m = sub.groupby("dt")["rr"].transform("mean")
    rr_s = sub.groupby("dt")["rr"].transform("std").replace(0, np.nan)
    dt = sub["dt"].to_numpy()
    rr = sub["rr"].to_numpy()
    rr_m_a = rr_m.to_numpy()
    rr_s_a = rr_s.to_numpy()
    n_workers = max(1, min(int(n_workers), len(acols) or 1))
    if n_workers <= 1:
        return _rankic_cols(dt, rr, rr_m_a, rr_s_a, acols, sub[acols].to_numpy())
    tasks = []
    for chunk in _split_chunks(acols, n_workers):
        tasks.append((dt, rr, rr_m_a, rr_s_a, chunk, sub[chunk].to_numpy()))
    out = {}
    ctx = get_context("spawn")
    with ctx.Pool(processes=len(tasks), initializer=_pool_init) as pool:
        for part in pool.map(_rankic_worker, tasks):
            out.update(part)
    return out


def compute_lifecycle_status_many(ic_by_factor, win, k_thr, dur, n_workers=1):
    """对每个因子的 IC 序列算生命周期状态。n_workers>1 时多进程。"""
    acols = list(ic_by_factor)
    n_workers = max(1, min(int(n_workers), len(acols) or 1))
    if n_workers <= 1:
        return {c: compute_lifecycle_status(ic_by_factor[c], win, k_thr, dur) for c in acols}
    tasks = [
        (c, ic_by_factor[c].to_numpy(), ic_by_factor[c].index, win, k_thr, dur)
        for c in acols
    ]
    ctx = get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_pool_init) as pool:
        return dict(pool.map(_life_worker, tasks))


def compute_lifecycle_status(ic_series, win=60, k_thr=1.5, dur_days=20, baseline_win=250):
    """镜像 viz/app.js 的 computeLife：返回 status Series(index=dt)。
    滚动 IC 均值 → 滚动基准(250日均值) + 滚动均值自身 std → Z 偏离 + |IC|<0.02 + 持续天数 → 四态。
    NaN（早期基准未稳定）记为 'unknown'，由调用方回退 |IC|>0.02。"""
    s = ic_series.dropna()
    if len(s) == 0:
        return pd.Series(dtype=str)
    roll_mean = s.rolling(win, min_periods=max(10, int(win * 0.6))).mean()
    base_mean = roll_mean.rolling(baseline_win, min_periods=60).mean()
    roll_std = roll_mean.rolling(baseline_win, min_periods=60).std()
    lb = base_mean - k_thr * roll_std
    lb2 = base_mean - 1.5 * roll_std
    abs_low = roll_mean.abs() < 0.02
    status = pd.Series("unknown", index=s.index, dtype=object)
    warn_streak = 0
    degr_streak = 0
    for i in range(len(s)):
        rm, bm, rs = roll_mean.iloc[i], base_mean.iloc[i], roll_std.iloc[i]
        if pd.isna(rm) or pd.isna(bm) or pd.isna(rs):
            warn_streak = 0; degr_streak = 0
            continue
        al = bool(abs_low.iloc[i])
        if al or rm < lb2.iloc[i]:
            degr_streak += 1; warn_streak = 0
        elif rm < lb.iloc[i]:
            warn_streak += 1; degr_streak = 0
        else:
            warn_streak = 0; degr_streak = 0
        st = "healthy"
        if al and degr_streak >= dur_days:
            st = "failed"
        elif degr_streak >= dur_days:
            st = "degraded"
        elif warn_streak >= max(5, dur_days / 2):
            st = "warning"
        elif warn_streak > 0 or degr_streak > 0:
            st = "warning"
        status.iloc[i] = st
    return status


def screen_factors(df, acols, screen_idx, ic_thr):
    """逐日 RankIC 均值，返回入选因子列表与各自 IC。"""
    sub = df.loc[screen_idx, ["dt", "代码", "future_return"] + acols]
    valid = sub["future_return"].notna()
    sub = sub[valid].copy()
    dt = sub["dt"]
    rr = sub.groupby("dt")["future_return"].rank()
    rr_m = rr.groupby(dt).transform("mean")
    rr_s = rr.groupby(dt).transform("std").replace(0, np.nan)
    ic_means = {}
    for c in acols:
        rf = sub.groupby("dt")[c].rank()
        rf_m = rf.groupby(dt).transform("mean")
        rf_s = rf.groupby(dt).transform("std").replace(0, np.nan)
        cov = ((rf - rf_m) * (rr - rr_m)).groupby(dt).transform("mean")
        corr = cov / (rf_s * rr_s)
        ic_means[c] = float(corr.groupby(dt).mean().mean())
    selected = [c for c in acols if abs(ic_means.get(c, 0) or 0) > ic_thr]
    return selected, ic_means


def mean_daily_spearman(df, cols, idx):
    """训练窗内按日算因子间 Spearman，再对交易日取平均。

    每日一张横截面相关矩阵：行=当日股票，列=因子值（parquet 中已行业+市值中性化）。
    按日内排名后的 Spearman，对单调变换稳健，更贴近 IC（Rank）口径；不在这里 clip。
    返回 DataFrame，index/columns=cols。
    """
    if not cols:
        return pd.DataFrame()
    sub = df.loc[idx, ["dt"] + cols]
    mats = []
    for _, g in sub.groupby("dt"):
        if len(g) < 10:
            continue
        c = g[cols].corr(method="spearman")
        if c is None or c.empty:
            continue
        mats.append(c.values)
    n = len(cols)
    if not mats:
        return pd.DataFrame(np.eye(n), index=cols, columns=cols)
    mean = np.nanmean(np.stack(mats), axis=0)
    return pd.DataFrame(mean, index=cols, columns=cols)


def filter_by_correlation(selected, corr, ic_means, threshold=DEFAULT_MAX_CORR):
    """按 |IC| 从高到低贪心保留，与已留因子 |ρ|>=threshold 则剔除。

    留下的集合满足任意两两 |日均 Spearman| < threshold。
    返回 (kept, dropped) ，dropped 为 {col, kept, corr} 列表。
    """
    if not selected:
        return [], []
    if corr is None or corr.empty:
        return list(selected), []
    ordered = sorted(selected, key=lambda c: -abs(ic_means.get(c, 0) or 0))
    kept, dropped = [], []
    for col in ordered:
        conflict = None
        for k in kept:
            if col not in corr.index or k not in corr.columns:
                continue
            r = corr.loc[col, k]
            if pd.isna(r) or abs(float(r)) >= threshold:
                conflict = (k, float(r) if pd.notna(r) else float("nan"))
                break
        if conflict is not None:
            dropped.append({
                "col": col,
                "kept": conflict[0],
                "corr": round(conflict[1], 4) if np.isfinite(conflict[1]) else None,
            })
        else:
            kept.append(col)
    return kept, dropped


def standardize_train(df, selected, train_idx, global_cols):
    """与生产 prepare 一致：global_cols 用训练窗口 mean/std，其余按日横截面 z-score。返回 (X ndarray, global_params)。"""
    sub = df.loc[train_idx, ["dt"] + selected].copy()
    gparams = {}
    for c in global_cols:
        if c in selected:
            m = float(sub[c].mean()); s = float(sub[c].std())
            if not np.isfinite(s) or s == 0:
                s = 1.0
            sub[c] = (sub[c] - m) / s
            gparams[c] = {"mean": m, "std": s}
    daily_cols = [c for c in selected if c not in gparams]
    for c in daily_cols:
        m = sub.groupby("dt")[c].transform("mean")
        s = sub.groupby("dt")[c].transform("std").replace(0, np.nan).fillna(1)
        sub[c] = (sub[c] - m) / s
    X = sub[selected].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-5, 5).values
    return X, gparams


def train_cohort(df, acols, T, dates, screen_win, train_win, ic_thr, global_cols, min_factors=10,
                 screen_mode="lifecycle", life_status=None, life_at=None, life_win=60, life_kthr=1.5, life_dur=20,
                 max_corr=DEFAULT_MAX_CORR, model_type="linear", xgb_dir=None):
    ti = dates.index(T)
    train_lo = max(0, ti - train_win)
    screen_lo = max(0, ti - screen_win)
    train_idx = df.index[(df["dt"] >= dates[train_lo]) & (df["dt"] < T)].values
    screen_idx = df.index[(df["dt"] >= dates[screen_lo]) & (df["dt"] < T)].values
    if len(train_idx) < 1000:
        raise ValueError(f"训练数据不足: {len(train_idx)} 行")
    selected, ic_means = screen_factors(df, acols, screen_idx, ic_thr)
    # 生命周期筛选：仅保留 healthy 因子（unknown 回退 |IC|>0.02）
    if screen_mode == "lifecycle" and (life_at is not None or life_status is not None):
        if life_at is None:
            prev_dates = [d for d in dates if d < T]
            T_prev = prev_dates[-1] if prev_dates else None
            life_at = _snapshot_life(life_status, T_prev, acols)
        healthy, ic_fallback = [], []
        for c in acols:
            s = life_at.get(c, "unknown")
            if s == "healthy":
                healthy.append(c)
            elif s == "unknown":
                if abs(ic_means.get(c, 0) or 0) > ic_thr:
                    ic_fallback.append(c)
        selected = healthy + ic_fallback
        if len(selected) < min_factors:
            pool = [c for c in acols if c not in selected]
            ranked = sorted(pool, key=lambda c: -abs(ic_means.get(c, 0) or 0))
            selected = selected + ranked[:max(min_factors, 15) - len(selected)]
    elif len(selected) < min_factors:
        # ic 模式兜底：按 |IC| 取 top-N
        ranked = sorted(acols, key=lambda c: -abs(ic_means.get(c, 0) or 0))[:max(min_factors, 15)]
        selected = ranked
    n_before_corr = len(selected)
    corr = mean_daily_spearman(df, selected, train_idx)
    selected, dropped_corr = filter_by_correlation(selected, corr, ic_means, threshold=max_corr)
    if not selected:
        # 极端情况：全部互相关，至少保留 |IC| 最大的一个
        selected = [dropped_corr[0]["kept"]] if dropped_corr else []
        dropped_corr = [d for d in dropped_corr if d["col"] not in selected]
    max_abs_before = 0.0
    max_abs_after = 0.0
    if corr is not None and not corr.empty and n_before_corr >= 2:
        abs_c = corr.abs().values.copy()
        np.fill_diagonal(abs_c, 0.0)
        max_abs_before = float(np.nanmax(abs_c)) if np.isfinite(abs_c).any() else 0.0
    if selected and corr is not None and not corr.empty and len(selected) >= 2:
        sub = corr.loc[selected, selected].abs().values.copy()
        np.fill_diagonal(sub, 0.0)
        max_abs_after = float(np.nanmax(sub)) if np.isfinite(sub).any() else 0.0
    corr_filter = {
        "threshold": max_corr,
        "n_before": n_before_corr,
        "n_after": len(selected),
        "max_abs_corr_before": round(max_abs_before, 4),
        "max_abs_corr_after": round(max_abs_after, 4),
        "dropped": dropped_corr,
    }
    X, gparams = standardize_train(df, selected, train_idx, global_cols)
    y = df.loc[train_idx, "future_return"].values
    m = ~np.isnan(y)
    X, y = X[m], y[m]
    ic_selected = {c: round(ic_means.get(c, 0) or 0, 5) for c in selected}
    date_s = str(pd.Timestamp(T).date())
    out = {
        "cohort_date": date_s,
        "scale_mode": "daily_cross_section",
        "screen_mode": screen_mode,
        "model_type": model_type,
        "model_feature_columns": selected,
        "global_scale_columns": gparams,
        "rolling_scale_columns": [],
        "n_train_rows": int(len(y)),
        "n_factors": len(selected),
        "screen_ic": ic_selected,
        "corr_filter": corr_filter,
        "train_win": train_win,
        "screen_win": screen_win,
    }
    if model_type == "xgb":
        booster_json, importance = _fit_xgb(X, y, selected)
        if xgb_dir:
            os.makedirs(xgb_dir, exist_ok=True)
            with open(os.path.join(xgb_dir, f"{date_s}.json"), "w", encoding="utf-8") as f:
                f.write(booster_json)
        out["model_file"] = f"{ROLLING_XGB_RELDIR}/{date_s}.json"
        out["feature_importance"] = importance
        out["xgb_objective"] = XGB_DEFAULT_PARAMS["objective"]
        return out
    Xc = np.column_stack([np.ones(len(X)), X])
    coef_full, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    out["intercept"] = float(coef_full[0])
    out["coef"] = [float(v) for v in coef_full[1:]]
    return out


_COHORT_CTX = None


def _snapshot_life(life_status, T_prev, acols):
    """只取 T_prev 当天各因子状态，避免把全历史 Series 打进每个 worker。"""
    if life_status is None:
        return None
    out = {}
    for c in acols:
        st = life_status.get(c)
        s = "unknown"
        if st is not None and T_prev is not None and T_prev in st.index:
            s = st.loc[T_prev]
        out[c] = s
    return out


def _cohort_init(acols, screen_win, train_win, ic_thr, global_cols, screen_mode, max_corr,
                 model_type, xgb_dir):
    global _COHORT_CTX
    _apply_thread_limit(1)
    _COHORT_CTX = {
        "acols": acols,
        "screen_win": screen_win,
        "train_win": train_win,
        "ic_thr": ic_thr,
        "global_cols": global_cols,
        "screen_mode": screen_mode,
        "max_corr": max_corr,
        "model_type": model_type,
        "xgb_dir": xgb_dir,
    }


def _cohort_worker(payload):
    df_slice, T, dates_slice, life_at = payload
    ctx = _COHORT_CTX
    return train_cohort(
        df_slice, ctx["acols"], T, dates_slice,
        ctx["screen_win"], ctx["train_win"], ctx["ic_thr"], ctx["global_cols"],
        screen_mode=ctx["screen_mode"], life_at=life_at, max_corr=ctx["max_corr"],
        model_type=ctx["model_type"], xgb_dir=ctx["xgb_dir"],
    )


def _iter_cohort_payloads(df, retrain_dates, dates, train_win, acols, life_status):
    """每个任务只切 [T-train_win, T) 窗口，不把全表发给 worker。"""
    for T in retrain_dates:
        ti = dates.index(T)
        train_lo = max(0, ti - train_win)
        t0 = dates[train_lo]
        df_slice = df.loc[(df["dt"] >= t0) & (df["dt"] < T)].copy()
        dates_slice = list(dates[train_lo:ti + 1])
        T_prev = dates[ti - 1] if ti > 0 else None
        yield (df_slice, T, dates_slice, _snapshot_life(life_status, T_prev, acols))


def _print_cohort(c):
    top3 = sorted(c["screen_ic"].items(), key=lambda kv: -abs(kv[1]))[:3]
    cf = c.get("corr_filter") or {}
    corr_msg = ""
    if cf:
        corr_msg = (f", corr {cf.get('n_before')}->{cf.get('n_after')} "
                    f"max|{cf.get('max_abs_corr_before')}->{cf.get('max_abs_corr_after')}| "
                    f"drop {len(cf.get('dropped') or [])}")
    if c.get("model_type") == "xgb":
        gain_top = (c.get("feature_importance") or [])[:3]
        gain_msg = [(g["col"], g["gain"]) for g in gain_top]
        print(f"  {c['cohort_date']}: 入选 {c['n_factors']} 因子, 训练 {c['n_train_rows']} 行, "
              f"xgb{corr_msg}, gain top3={gain_msg}, IC top3={top3}", flush=True)
        return
    print(f"  {c['cohort_date']}: 入选 {c['n_factors']} 因子, 训练 {c['n_train_rows']} 行, "
          f"intercept={c.get('intercept', 0):.6f}{corr_msg}, IC top3={top3}", flush=True)


def train_cohorts_parallel(df, retrain_dates, dates, n_workers, acols, screen_win, train_win,
                           ic_thr, global_cols, screen_mode, life_status, max_corr,
                           model_type="linear", xgb_dir=None):
    """n_workers>1 且多个 cohort 时，4 进程各训一个窗口；imap(chunksize=1) 避免 79 份窗口同时进队列。"""
    if n_workers <= 1 or len(retrain_dates) <= 1:
        out = []
        for T in retrain_dates:
            c = train_cohort(
                df, acols, T, dates, screen_win, train_win, ic_thr, global_cols,
                screen_mode=screen_mode, life_status=life_status, max_corr=max_corr,
                model_type=model_type, xgb_dir=xgb_dir,
            )
            _print_cohort(c)
            out.append(c)
        return out
    n = min(int(n_workers), len(retrain_dates))
    print(f"  cohort 训练 {n} 进程（每进程仅 train_win 日窗口，不复制全表）...", flush=True)
    ctx = get_context("spawn")
    sem = BoundedSemaphore(n)

    def _gen():
        for payload in _iter_cohort_payloads(df, retrain_dates, dates, train_win, acols, life_status):
            sem.acquire()
            yield payload

    out = []
    with ctx.Pool(
        processes=n,
        initializer=_cohort_init,
        initargs=(acols, screen_win, train_win, ic_thr, global_cols, screen_mode, max_corr,
                  model_type, xgb_dir),
    ) as pool:
        for c in pool.imap_unordered(_cohort_worker, _gen(), chunksize=1):
            sem.release()
            _print_cohort(c)
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi1000", "csi800"])
    ap.add_argument("--cache-dir", default=None,
                    help="因子缓存目录。默认使用 universe 对应生产目录；影子实验可显式指定")
    ap.add_argument("--retrain-date", default=None, help="重训日(预测日)，默认最后交易日")
    ap.add_argument("--all", action="store_true", help="生成全历史 cohort（从 --start 起每 20 交易日）")
    ap.add_argument("--start", default="2025-01-01", help="--all 模式起始日")
    ap.add_argument("--screen-win", type=int, default=60)
    ap.add_argument("--train-win", type=int,
                    default=int(os.environ.get("ROLLING_TRAIN_WIN", "250")),
                    help="线性回归训练窗口（交易日数，默认 250；也可用环境变量 ROLLING_TRAIN_WIN）")
    ap.add_argument("--ic-thr", type=float, default=0.02)
    ap.add_argument("--retrain-freq", type=int, default=5)
    ap.add_argument("--global-cols", default=",".join(DEFAULT_GLOBAL_COLS))
    ap.add_argument("--force", action="store_true", help="强制重训当前日（忽略到期检查）")
    ap.add_argument("--screen-mode", default="lifecycle", choices=["lifecycle", "ic"],
                    help="因子筛选模式：lifecycle=仅取生命周期 healthy 因子（unknown 回退 |IC|>0.02）；ic=仅 |IC|>0.02")
    ap.add_argument("--life-win", type=int, default=60, help="生命周期滚动 IC 窗口")
    ap.add_argument("--life-kthr", type=float, default=1.5, help="生命周期偏离阈值 σ")
    ap.add_argument("--life-dur", type=int, default=20, help="生命周期持续天数")
    ap.add_argument("--max-corr", type=float, default=DEFAULT_MAX_CORR,
                    help="入选因子日均横截面 Spearman |corr| 上限（严格小于该值才保留，默认 0.6）")
    ap.add_argument("--workers", type=int, default=_DEFAULT_WORKERS,
                    help="RankIC / 生命周期 / cohort 多进程数（默认 4；每进程 1 个 BLAS 线程，适配 8GB）")
    ap.add_argument("--model", default="linear", choices=["linear", "xgb"],
                    help="拟合器：linear=lstsq（默认，写 rolling_weights.json）；"
                         "xgb=XGBoost（写 rolling_weights_xgb.json + rolling_xgb/）")
    args = ap.parse_args()
    n_workers = max(1, args.workers)
    if args.train_win < 20:
        raise SystemExit(f"--train-win 过小: {args.train_win}（至少 20 个交易日）")
    if args.model == "xgb":
        try:
            import xgboost  # noqa: F401
        except ImportError:
            raise SystemExit("请安装 xgboost: pip install xgboost")

    fp = universe_factor_paths(args.universe) if universe_factor_paths else None
    cache_dir = args.cache_dir or (
        fp["cache_dir"] if fp else os.path.join(BASE, f"factor_cache_{args.universe}")
    )
    df = load_parquet(cache_dir)
    acols = alpha_cols(df)
    drop = excluded_alpha_cols(cache_dir, acols)
    if drop:
        print(f"[{args.universe}] 排除特征 {sorted(drop)}（{', '.join(EXCLUDED_EXPR_NAMES)}）")
        acols = [c for c in acols if c not in drop]
    dates = sorted(df["dt"].unique())
    global_cols = [c for c in args.global_cols.split(",") if c and c not in drop]

    # 生命周期筛选：预计算每个因子的逐日 IC → 状态序列（仅 lifecycle 模式需要）
    life_status = None
    if args.screen_mode == "lifecycle":
        print(f"[{args.universe}] 预计算逐日 RankIC + 生命周期状态"
              f"（{n_workers} 进程, win={args.life_win}, k={args.life_kthr}, dur={args.life_dur})...")
        ic_by_factor = compute_daily_rankic(df, acols, n_workers=n_workers)
        life_status = compute_lifecycle_status_many(
            ic_by_factor, args.life_win, args.life_kthr, args.life_dur, n_workers=n_workers
        )

    model_type = args.model
    xgb_dir = os.path.join(cache_dir, ROLLING_XGB_RELDIR) if model_type == "xgb" else None
    out_path = os.path.join(cache_dir, rolling_weights_filename(model_type))
    existing = {"cohorts": []}
    if os.path.exists(out_path):
        try:
            existing = json.load(open(out_path))
        except Exception:
            existing = {"cohorts": []}
    existing_cohorts = existing.get("cohorts", [])

    if args.all:
        start_ts = pd.Timestamp(args.start)
        start_i = next(i for i, d in enumerate(dates) if d >= start_ts)
        retrain_dates = [dates[i] for i in range(start_i, len(dates), args.retrain_freq)]
    else:
        T = pd.Timestamp(args.retrain_date) if args.retrain_date else dates[-1]
        if T not in dates:
            T = max(d for d in dates if d <= T)
        # 到期检查：距最近 cohort 不足 retrain_freq 个交易日则跳过（除非 --force）
        if not args.force and existing_cohorts:
            last_cohort_date = pd.Timestamp(existing_cohorts[-1]["cohort_date"])
            ti_T = dates.index(T)
            ti_last = dates.index(last_cohort_date) if last_cohort_date in dates else -1
            gap = ti_T - ti_last
            if gap < args.retrain_freq:
                print(f"[{args.universe}] 未到期：最近 cohort {last_cohort_date.date()} 距今 {gap} 个交易日 < {args.retrain_freq}，跳过（--force 可强制）")
                return
        retrain_dates = [T]

    print(f"[{args.universe}] 滚动训练({args.screen_mode}, model={model_type}): {len(retrain_dates)} 个 cohort, "
          f"train_win={args.train_win}日, screen_win={args.screen_win}日, "
          f"workers={n_workers}, cache={cache_dir}")
    new_cohorts = train_cohorts_parallel(
        df, retrain_dates, dates, n_workers, acols,
        args.screen_win, args.train_win, args.ic_thr, global_cols,
        args.screen_mode, life_status, args.max_corr,
        model_type=model_type, xgb_dir=xgb_dir,
    )

    # 合并去重（按 cohort_date 覆盖）
    by_date = {c["cohort_date"]: c for c in existing_cohorts}
    for c in new_cohorts:
        by_date[c["cohort_date"]] = c
    all_cohorts = sorted(by_date.values(), key=lambda c: c["cohort_date"])
    out = {"scale_mode": "daily_cross_section", "screen_mode": args.screen_mode,
           "model_type": model_type,
           "global_cols_default": global_cols, "max_corr": args.max_corr,
           "train_win": args.train_win, "screen_win": args.screen_win,
           "cohorts": all_cohorts}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"已保存 {len(all_cohorts)} 个 cohort -> {out_path}")


if __name__ == "__main__":
    main()
