#!/usr/bin/env python3
"""
alpha 因子可视化后端：单文件 http.server，无第三方依赖。
- GET /                      -> index.html
- GET /data/<file>           -> 静态数据 JSON
- GET /api/factors           -> 因子元数据
- GET /api/summary           -> 各指数末日信息
- GET /api/ic?index=csi300   -> 该指数 IC 时序缓存
- GET /api/cross?index=&date=&factor= -> 单日横截面(排序表+5分组收益+当日IC)
- GET /api/dates?index=      -> 可用日期列表
- GET /api/stock_kline?index=&code=&days= -> 单只股票 K线+成交量+MACD(DIF/DEA)
- GET /api/update_data?index=csi300  -> 后台触发该 universe 9 步更新流水线（含大盘择时）
- GET /api/update_status            -> 查询更新流水线进度
- GET /api/report_json?src=...      -> 从报表 HTML 抽取内嵌 JSON（基本面/宏观/择时/回测等）
"""
import json
import os
import re
import sys
import gzip
import subprocess
import threading
import datetime
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
INDICES = ["csi300", "csi500", "csi1000"]

# 缓存：parquet 按 index 懒加载（按文件 mtime 自动失效）
_PARQUETS = {}
_FACTORS = None
_SUMMARY = None
_NAMES = None
_DATES_CACHE = {}  # index -> api_dates 结果；parquet 重载时自动作废
_GZIP_FILE_CACHE = {}  # path -> {mtime, gz}；静态文件 gzip 字节复用，按 mtime 失效

# 与 tools/steps.py 对齐（含 alpha001）；日更实际以缓存列为准（--alpha-from-cache）
ALPHA_LIST = (
    "alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,"
    "alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,"
    "alpha042,alpha166,alpha142,alpha120,alpha037,alpha001,alpha054,alpha061,alpha185,alpha098,"
    "alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,"
    "alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,"
    "alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,"
    "alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,"
    "alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,"
    "alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,"
    "alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,"
    "alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,"
    "alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,"
    "alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,"
    "alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205,alpha208"
)
def _resolve_python() -> str:
    env_py = os.environ.get("ALPHA_CRAFT_PYTHON")
    if env_py and os.path.isfile(env_py):
        return env_py
    default = "/root/miniconda3/bin/python3"
    if os.path.isfile(default):
        return default
    return sys.executable


_PY = _resolve_python()


def get_names():
    global _NAMES
    if _NAMES is None:
        names = {}
        import os
        mb_path = os.path.join(ROOT, "data", "stock_main_business.csv")
        if os.path.exists(mb_path):
            import pandas as pd
            mb = pd.read_csv(mb_path, usecols=["代码", "股票简称"]).drop_duplicates("代码")
            names = dict(zip(mb["代码"], mb["股票简称"]))
        for idx in INDICES:
            p = os.path.join(ROOT, "data", "predict", f"predict_{idx}_linear.csv")
            if os.path.exists(p):
                import pandas as pd
                d = pd.read_csv(p, usecols=["代码", "股票名称"]).drop_duplicates("代码")
                for _, r in d.iterrows():
                    names.setdefault(r["代码"], r["股票名称"])
        _NAMES = names
    return _NAMES


def _parquet_path(index):
    return os.path.join(ROOT, f"factor_cache_{index}", "factor_values.parquet")


# 基础列：几乎所有端点都要用，且体积小（~30MB / 90万行），单独缓存可秒级加载
_BASE_COLS = ("dt", "代码", "future_return", "行业类型")


def get_parquet(index, columns=None):
    """按需读列 + 按 mtime 自动重载。

    columns: 需要的列名列表；None = 读全部列。内部按 (index, frozenset(columns-or-all))
    分桶缓存。parquet 是列式存储，只读少数列比读全部 106 列快 10+ 倍
    （721MB 全列 ~33s vs 7 列 ~2.7s，网络盘上差距更明显）。

    mtime 变化（cache_update 每次重写整个 parquet）时，清掉该 index 的全部桶 + _DATES_CACHE。
    """
    path = _parquet_path(index)
    mtime = os.path.getmtime(path)
    key_set = frozenset(columns) if columns is not None else None
    cache_key = (index, key_set)
    cur = _PARQUETS.get(cache_key)
    # 任意桶的 mtime 过期 → 清掉该 index 的所有桶（同一 parquet，要么全旧要么全新）
    if cur is None or cur["mtime"] != mtime:
        # 检查同 index 其他桶是否已记录最新 mtime（避免重复 stat + 重复全量读）
        need_cols = list(columns) if columns is not None else None
        cur = {"df": pd.read_parquet(path, columns=need_cols), "mtime": mtime}
        # 清掉该 index 旧 mtime 的所有桶
        for k in [k for k, v in _PARQUETS.items() if k[0] == index and v["mtime"] != mtime]:
            _PARQUETS.pop(k, None)
        _PARQUETS[cache_key] = cur
        _DATES_CACHE.pop(index, None)
    return cur["df"]


def get_factors():
    """读 viz/data/factors.json；文件更新后自动重载（mtime 变化）。"""
    global _FACTORS
    path = os.path.join(DATA_DIR, "factors.json")
    mtime = os.path.getmtime(path) if os.path.exists(path) else None
    cached = _FACTORS if isinstance(_FACTORS, dict) else None
    if cached is None or cached.get("mtime") != mtime:
        data = json.load(open(path, encoding="utf-8"))
        _FACTORS = {"data": data, "mtime": mtime}
    return _FACTORS["data"]


# 按 index 缓存 alpha_expressions 元数据（col -> name/family），避免全局 factors.json 映射不一致
_FACTOR_META_CACHE = {}
def get_factor_meta_indexed(index):
    """读 factor_cache_{index}/alpha_expressions.json，返回 [{col, name, family, idx}, ...]。
    各 universe 的 col->name 映射可能不同（因子加载顺序差异），用各自的映射保证一致。"""
    cache_key = index
    path = os.path.join(ROOT, f"factor_cache_{index}", "alpha_expressions.json")
    if not os.path.exists(path):
        return get_factors()  # 回退到全局 factors.json
    mtime = os.path.getmtime(path)
    cached = _FACTOR_META_CACHE.get(cache_key)
    if cached is None or cached.get("mtime") != mtime:
        exprs = json.load(open(path, encoding="utf-8"))
        cat_fallback = {}
        cat_path = os.path.join(ROOT, f"factor_cache_{index}", "factor_category_map.csv")
        if os.path.exists(cat_path):
            try:
                import csv
                with open(cat_path, encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        cat_fallback[r.get("factor", "")] = r.get("category") or "other"
            except Exception:
                pass
        meta = []
        for e in exprs:
            name = e["expression"]
            fam = e.get("primary_family") or cat_fallback.get(name) or "other"
            meta.append({"col": f"alpha_{e['alpha_idx']}", "name": name, "family": fam, "idx": e["alpha_idx"]})
        _FACTOR_META_CACHE[cache_key] = {"data": meta, "mtime": mtime}
    return _FACTOR_META_CACHE[cache_key]["data"]


def get_summary():
    """读 viz/data/summary.json；文件更新后自动重载（mtime 变化）。"""
    global _SUMMARY
    path = os.path.join(DATA_DIR, "summary.json")
    mtime = os.path.getmtime(path) if os.path.exists(path) else None
    cached = _SUMMARY if isinstance(_SUMMARY, dict) else None
    if cached is None or cached.get("mtime") != mtime:
        data = json.load(open(path, encoding="utf-8"))
        _SUMMARY = {"data": data, "mtime": mtime}
    return _SUMMARY["data"]


def col_for_name(name):
    for m in get_factors():
        if m["name"] == name:
            return m["col"]
    return None


def api_cross(index, date, factor_name):
    """持仓日语义：选中日期 H = 持仓日。
    因子值取自信号日 H-1（前一交易日收盘后生成），收益 = future_return(H-1) = H 当天持仓收益。
    这样末日(最后一个有 future_return 的信号日的次日)也有收益，且与「模型选股」模块日期含义一致。"""
    col = col_for_name(factor_name)
    if col is None:
        return {"error": "unknown factor"}
    df = get_parquet(index, columns=["dt", "代码", "future_return", "行业类型", col])
    dates = sorted(df["dt"].unique())
    H = pd.Timestamp(date)
    prev = None
    for d in dates:
        if d < H:
            prev = d
        else:
            break
    if prev is None:
        return {"error": "no signal day before hold date", "date": date}
    sub = df[df["dt"] == prev][["代码", "future_return", "行业类型", col]].copy()
    sub = sub.rename(columns={col: "factor", "future_return": "ret", "行业类型": "industry"})
    has_ret = bool(sub["ret"].notna().any())
    # 按因子值降序
    sub = sub.sort_values("factor", ascending=False).reset_index(drop=True)
    rows = []
    names = get_names()
    for _, r in sub.iterrows():
        rows.append({
            "code": r["代码"],
            "name": names.get(r["代码"], ""),
            "factor": None if pd.isna(r["factor"]) else round(float(r["factor"]), 5),
            "ret": None if pd.isna(r["ret"]) else round(float(r["ret"]) * 100, 3),
            "industry": None if pd.isna(r["industry"]) else str(r["industry"]),
        })
    # 5 分组平均持仓日收益（按因子值从高到低分 5 组）
    quintile = []
    if has_ret:
        valid = sub[sub["ret"].notna()].copy()
        if len(valid) >= 5:
            valid = valid.sort_values("factor", ascending=False).reset_index(drop=True)
            valid["q"] = pd.qcut(valid.index, 5, labels=["Q1高", "Q2", "Q3", "Q4", "Q5低"])
            grp = valid.groupby("q", observed=True)["ret"].agg(["mean", "count"])
            for q in ["Q1高", "Q2", "Q3", "Q4", "Q5低"]:
                if q in grp.index:
                    quintile.append({
                        "group": q,
                        "mean_ret_pct": round(float(grp.loc[q, "mean"]) * 100, 3),
                        "count": int(grp.loc[q, "count"]),
                    })
    # 持仓日 IC / RankIC（信号日因子 vs 持仓日收益）
    ic = None
    ric = None
    if has_ret and sub["factor"].notna().sum() >= 5:
        v = sub[sub["ret"].notna() & sub["factor"].notna()]
        if len(v) >= 5:
            ic = round(float(v["factor"].corr(v["ret"])), 5)
            ric = round(float(v["factor"].rank().corr(v["ret"].rank())), 5)
    return {
        "hold_date": date,
        "signal_date": str(prev.date()),
        "factor": factor_name,
        "index": index,
        "has_return": has_ret,
        "n_stocks": len(rows),
        "rows": rows,
        "quintile": quintile,
        "ic": ic,
        "rank_ic": ric,
    }


_FACTOR_GROUP_CACHE = {}  # (index, col, mtime, freq, top_pct) -> 结果；parquet 重写后自动失效

def api_factor_group_returns(index, factor_name, freq="W", top_pct=0.2):
    """因子方向分组收益（参考大盘择时图4 的逐年柱状）：
    每个信号日按因子值排序，取 top N% 做多、bottom N% 做空（做多-做空对冲），
    按 freq=D(按天) / W(按周) 聚合收益。
    top_pct 由前端传入（默认 0.2 = 20% 分组，即每组约 60 只）。"""
    col = col_for_name(factor_name)
    if col is None:
        return {"error": "unknown factor", "factor": factor_name}
    if freq not in ("D", "W"):
        freq = "W"
    top_pct = min(max(float(top_pct or 0.2), 0.02), 0.5)
    path = _parquet_path(index)
    mtime = os.path.getmtime(path)
    ck = (index, col, mtime, freq, round(top_pct, 3))
    cached = _FACTOR_GROUP_CACHE.get(ck)
    if cached is not None:
        return cached
    df = get_parquet(index, columns=["dt", "代码", col, "future_return"])
    sub = df[df["future_return"].notna() & df[col].notna()].copy()
    n_all = len(sub["dt"].unique())
    if n_all < 2:
        return {"error": "not enough data", "factor": factor_name}
    # 每日横截面：top 组均值 - bottom 组均值 = 当日多空对冲收益
    def _long_short(g):
        n = max(1, int(round(len(g) * top_pct)))
        s = g.sort_values(col, ascending=False)
        top = s["future_return"].head(n).mean()
        bot = s["future_return"].tail(n).mean()
        return pd.Series({"ls": float(top - bot),
                          "n_top": n, "n_stocks": int(len(g))})
    daily = sub.groupby("dt", observed=True).apply(_long_short, include_groups=False)
    daily = daily.dropna(subset=["ls"])
    if freq == "W":
        # 按自然周聚合（复合收益），标签取该周最后一个交易日
        rows = []
        for wk, g in daily.groupby(pd.Grouper(freq="W-FRI"), observed=True):
            if len(g) == 0 or pd.isna(wk):
                continue
            rows.append({
                "label": pd.Timestamp(g.index.max()).strftime("%m-%d"),
                "ls": float((1 + g["ls"]).prod() - 1),
                "n_days": int(len(g)),
                "n_top": int(g["n_top"].max()),
            })
        labels = [r["label"] for r in rows]
        values = [round(r["ls"] * 100, 3) for r in rows]
        n_days = [r["n_days"] for r in rows]
        n_top = [r["n_top"] for r in rows]
    else:
        labels = [pd.Timestamp(d).strftime("%m-%d") for d in daily.index]
        values = [round(v * 100, 3) for v in daily["ls"].values]
        n_days = [1] * len(daily)
        n_top = daily["n_top"].astype(int).tolist()
    # 逐年聚合（复合收益；日频直接按年分组，周频用每期收益按该期最后一天归年）
    yearly_rows = []
    dser = daily["ls"]
    if freq == "D":
        for y, g in dser.groupby(dser.index.year):
            if len(g):
                yearly_rows.append({"year": int(y), "ret": float((1 + g).prod() - 1), "n": int(len(g))})
    else:
        # 周序列：重算一次按周的完整日期 → 年份
        wk_rows = []
        for wk, g in daily.groupby(pd.Grouper(freq="W-FRI"), observed=True):
            if len(g) == 0 or pd.isna(wk):
                continue
            wk_rows.append((g.index.max(), float((1 + g["ls"]).prod() - 1)))
        for y in sorted({dt.year for dt, _ in wk_rows}):
            g = [r for dt, r in wk_rows if dt.year == y]
            if g:
                yearly_rows.append({"year": int(y), "ret": float(np.prod([1 + r for r in g]) - 1), "n": len(g)})
    ic_like = daily["ls"].mean()
    win_rate = float((daily["ls"] > 0).mean())
    out = {
        "index": index, "factor": factor_name, "col": col, "freq": freq,
        "top_pct": round(top_pct * 100, 1), "n_days": len(values),
        "avg_daily_pct": round(float(ic_like) * 100, 4),
        "win_rate": round(win_rate, 4),
        "dates": labels, "rets_pct": values,
        "n_days_per": n_days, "n_top": n_top,
        "yearly": [{"year": r["year"], "ret_pct": round(r["ret"] * 100, 2), "n": r["n"]} for r in yearly_rows],
        "last_date": str(pd.Timestamp(daily.index.max()).date()),
    }
    _FACTOR_GROUP_CACHE[ck] = out
    return out


def api_dates(index):
    """持仓日列表：每个交易日(dt[i], i>=1)作为持仓日，信号日=dt[i-1]。
    末尾追加一个合成末日(最后一信号日的次日)，用于查看最新因子与当日预测持仓。"""
    if index in _DATES_CACHE:
        return _DATES_CACHE[index]
    df = get_parquet(index, columns=list(_BASE_COLS))  # 复用预热的 base 缓存；若 parquet 被重写过会自动重载并清本缓存
    dates = sorted(df["dt"].unique())
    fr_by_dt = df.groupby("dt")["future_return"].apply(lambda s: s.isna().mean())
    out = []
    for i in range(1, len(dates)):
        sig = dates[i - 1]
        H = dates[i]
        out.append({
            "date": pd.Timestamp(H).strftime("%Y-%m-%d"),
            "has_return": bool(fr_by_dt.loc[sig] == 0.0),
        })
    last = pd.Timestamp(dates[-1])
    nxt = last + pd.Timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += pd.Timedelta(days=1)
    out.append({
        "date": nxt.strftime("%Y-%m-%d"),
        "has_return": bool(fr_by_dt.loc[last] == 0.0),
    })
    _DATES_CACHE[index] = out
    return out


def _rolling_json_path(index, model=None):
    cache = os.path.join(ROOT, f"factor_cache_{index}")
    lin = os.path.join(cache, "rolling_weights.json")
    xgb = os.path.join(cache, "rolling_weights_xgb.json")
    if model == "xgb":
        return xgb
    if model == "linear":
        return lin
    return lin if os.path.exists(lin) else xgb


def _load_rolling(index, model=None):
    path = _rolling_json_path(index, model)
    if not os.path.exists(path):
        return None, path
    return json.load(open(path)), path


def _standardize_cohort_X(sub, cols, gscale):
    X = sub[cols].astype(float).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in cols:
        if c in gscale:
            m = float(gscale[c]["mean"]); s = float(gscale[c]["std"])
            if not np.isfinite(s) or s == 0:
                s = 1.0
            X[c] = (X[c] - m) / s
    daily_cols = [c for c in cols if c not in gscale]
    if daily_cols:
        m = X[daily_cols].mean(axis=0).values
        s = X[daily_cols].std(axis=0, ddof=1).values
        m = np.where(np.isfinite(m), m, 0.0)
        s = np.where(np.isfinite(s) & (s != 0), s, 1.0)
        s = np.clip(s, 1e-12, 1e10)
        X[daily_cols] = (X[daily_cols].values - m) / s
    return X.fillna(0).clip(-5.0, 5.0)


def get_rolling(index, model=None):
    """读取 rolling_weights.json（或 rolling_weights_xgb.json），返回各 cohort 的入选因子及筛选 IC。
    映射 alpha_NN -> 展示名(name) + 主族(family)。"""
    rw, path = _load_rolling(index, model)
    if rw is None:
        return {"error": "no rolling_weights.json", "path": path}
    col_map = {f["col"]: f for f in get_factor_meta_indexed(index)}
    cohorts = []
    for c in rw.get("cohorts", []):
        sel = []
        for col in c.get("model_feature_columns", []):
            m = col_map.get(col, {})
            ic = c.get("screen_ic", {}).get(col)
            sel.append({"col": col, "name": m.get("name", col), "family": m.get("family", "其他"), "ic": ic})
        sel.sort(key=lambda x: -abs(x["ic"] or 0))
        cohorts.append({
            "cohort_date": c["cohort_date"],
            "n_factors": c.get("n_factors", len(sel)),
            "n_train_rows": c.get("n_train_rows"),
            "intercept": c.get("intercept"),
            "selected": sel,
        })
    cohorts_raw = rw.get("cohorts") or []
    train_win = rw.get("train_win") or rw.get("train_window")
    if not train_win and cohorts_raw:
        train_win = cohorts_raw[0].get("train_win")
    screen_win = rw.get("screen_win") or rw.get("screen_window") or rw.get("life_win")
    if not screen_win and cohorts_raw:
        screen_win = cohorts_raw[0].get("screen_win")
    model_type = rw.get("model_type") or (cohorts_raw[0].get("model_type") if cohorts_raw else "linear")
    return {"index": index, "ic_threshold": 0.02,
            "screen_window": int(screen_win or 60),
            "train_window": int(train_win or 250),
            "screen_mode": rw.get("screen_mode", "ic"),
            "model_type": model_type or "linear",
            "life_win": rw.get("life_win", 60), "life_kthr": rw.get("life_kthr", 1.5), "life_dur": rw.get("life_dur", 20),
            "cohorts": cohorts}


def _compute_life_status(ser, win, k_thr, dur_days, baseline_win=250):
    """镜像 rolling_train.compute_lifecycle_status / app.js computeLife（带宽法）。"""
    s = ser.dropna()
    if len(s) == 0:
        return pd.Series(dtype=object)
    roll_mean = s.rolling(win, min_periods=max(10, int(win * 0.6))).mean()
    base_mean = roll_mean.rolling(baseline_win, min_periods=60).mean()
    roll_std = roll_mean.rolling(baseline_win, min_periods=60).std()
    lb = base_mean - k_thr * roll_std
    lb2 = base_mean - 1.5 * roll_std
    abs_low = roll_mean.abs() < 0.02
    status = pd.Series("unknown", index=s.index, dtype=object)
    warn_streak = 0; degr_streak = 0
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


_LIFE_STATUS = {}
def get_healthy_factors(index, hold_date, model=None):
    """持仓日 H -> 离 H 最近的模型训练日(active cohort_date <= H) -> 该 cohort 训练时入选的因子。
    这些因子就是训练时按生命周期筛出的 healthy 因子（unknown 回退 |IC|>0.02），
    与 SHAP 归因卡片使用的 cohort 完全一致，避免用信号日状态导致的错配。"""
    rw, path = _load_rolling(index, model)
    if rw is None:
        return {"error": "no rolling_weights.json", "index": index, "path": path}
    cohorts = sorted(rw.get("cohorts", []), key=lambda c: c["cohort_date"])
    H = pd.Timestamp(hold_date)
    cohort = None
    for c in cohorts:
        if pd.Timestamp(c["cohort_date"]) <= H:
            cohort = c
        else:
            break
    if cohort is None:
        return {"error": "no training cohort before hold date", "hold_date": hold_date}
    cols = list(cohort.get("model_feature_columns") or [])
    indexed_meta = get_factor_meta_indexed(index)
    col2name = {f["col"]: f["name"] for f in indexed_meta}
    factors = sorted(col2name.get(c, c) for c in cols)
    return {"index": index, "hold_date": hold_date, "train_date": cohort["cohort_date"],
            "n_total": len(indexed_meta), "n_healthy": len(factors), "factors": factors}


# 可解释因子短义（与 tools/steps.KEY_FACTORS 对齐；未知因子前端只展示名称+族）
_FACTOR_MEANING = {
    "alpha046": "均线是否高于现价",
    "alpha015": "开盘缺口（高开/低开幅度）",
    "alpha168": "是否缩量",
    "alpha171": "收盘位置+开盘幂加权",
    "alpha185": "实体相对大小",
    "alpha191": "量价配合+收盘在中枢下",
    "alpha134": "12日涨幅带量",
    "alpha198": "昨日涨跌方向×近20日最大波动",
    "alpha135": "20日收益的平滑",
    "alpha205": "收盘相对vwap",
    "alpha120": "收盘相对vwap",
    "alpha002": "收盘位置一日变化",
    "alpha111": "放量×收盘位置的快慢均线差",
    "alpha183": "24日收盘偏离均值幅度",
    "alpha122": "长期趋势变化率",
}


def get_shap(index, hold_date, model=None):
    """持仓日 H -> 信号日 H-1 -> active cohort -> SHAP 归因。
    线性: SHAP_j(s) = coef_j * (x_std_j(s) - day_mean_j)。
    XGB: TreeSHAP（pred_contribs），最后一列为 bias。
    返回当天持仓每只股票的局部归因：贡献最大 / 第二大 / 第三大因子。"""
    rw, path = _load_rolling(index, model)
    if rw is None:
        return {"error": "no rolling_weights.json", "path": path}
    cohorts = sorted(rw.get("cohorts", []), key=lambda c: c["cohort_date"])
    df = get_parquet(index)  # shap 需要几乎全部因子列，按需读列收益有限，读全列
    dates = sorted(df["dt"].unique())
    H = pd.Timestamp(hold_date)
    sig = None
    for d in dates:
        if d < H: sig = d
        else: break
    if sig is None:
        return {"error": "no signal day before hold date", "hold_date": hold_date}
    cohort = None
    for c in cohorts:
        if pd.Timestamp(c["cohort_date"]) <= sig:
            cohort = c
        else:
            break
    if cohort is None:
        return {"error": "no active cohort for signal date", "signal_date": str(sig.date())}
    cols = list(cohort["model_feature_columns"])
    gscale = cohort.get("global_scale_columns") or {}
    sub = df[df["dt"] == sig].copy()
    if len(sub) == 0:
        return {"error": "no factor data for signal date", "signal_date": str(sig.date())}
    X = _standardize_cohort_X(sub, cols, gscale)
    Xa = X.values
    is_xgb = (rw.get("model_type") == "xgb") or (cohort.get("model_type") == "xgb") or not cohort.get("coef")
    if is_xgb:
        rel = cohort.get("model_file")
        if not rel:
            return {"error": "xgb cohort missing model_file"}
        booster_path = rel if os.path.isabs(rel) else os.path.join(ROOT, f"factor_cache_{index}", rel)
        if not os.path.exists(booster_path):
            return {"error": f"xgb booster missing: {booster_path}"}
        try:
            import xgboost as xgb
        except ImportError:
            return {"error": "xgboost not installed"}
        booster = xgb.Booster()
        booster.load_model(booster_path)
        booster.set_param({"nthread": 1})
        dmat = xgb.DMatrix(Xa, feature_names=cols)
        contrib = booster.predict(dmat, pred_contribs=True)
        shap = contrib[:, :-1]
        pred = contrib.sum(axis=1)
        intercept = float(np.mean(contrib[:, -1]))
        baseline = intercept
    else:
        coef = np.asarray(cohort["coef"], dtype=float)
        intercept = float(cohort["intercept"])
        if len(coef) != len(cols):
            return {"error": "coef/cols length mismatch"}
        day_mean = Xa.mean(axis=0)
        shap = (Xa - day_mean) * coef
        pred = intercept + Xa @ coef
        baseline = float(intercept + day_mean @ coef)
    fam_map = {f["col"]: f["family"] for f in get_factors()}
    name_map = {f["col"]: f["name"] for f in get_factors()}
    names = get_names()
    sub_reset = sub.reset_index(drop=True)
    code_to_pos = {str(sub_reset.iloc[i]["代码"]): i for i in range(len(sub_reset))}

    # 持仓名单与「模型选股」表对齐（predict csv 前 5）；找不到则回退 raw pred 前 5
    picks_info = get_model_picks(index, hold_date)
    pick_rows = picks_info.get("picks") or []
    if not pick_rows:
        order = np.argsort(-pred)
        pick_rows = []
        for p in order[:5]:
            code = str(sub_reset.iloc[int(p)]["代码"])
            ind = sub_reset.iloc[int(p)].get("行业类型")
            pick_rows.append({
                "code": code, "name": names.get(code, ""),
                "industry": None if pd.isna(ind) else str(ind),
                "pred": round(float(pred[int(p)]) * 100, 3),
            })

    RANK_LABELS = ("贡献最大", "第二大", "第三大")
    picks = []
    for pinfo in pick_rows:
        code = str(pinfo["code"])
        pos = code_to_pos.get(code)
        if pos is None:
            continue
        shap_i = shap[int(pos)]
        order_j = np.argsort(-shap_i)  # 有向贡献降序：推高预测的因子排前
        top3 = []
        for rank, j in enumerate(order_j[:3]):
            c = cols[int(j)]
            nm = name_map.get(c, c)
            shap_v = float(shap_i[int(j)])
            top3.append({
                "rank": rank + 1,
                "label": RANK_LABELS[rank],
                "col": c,
                "name": nm,
                "family": fam_map.get(c, "其他"),
                "meaning": _FACTOR_MEANING.get(nm, ""),
                "shap": round(shap_v, 6),
                "shap_pct": round(shap_v * 100, 4),
            })
        top_factors = []
        for j in order_j[:8]:
            c = cols[int(j)]
            nm = name_map.get(c, c)
            shap_v = float(shap_i[int(j)])
            top_factors.append({
                "name": nm,
                "family": fam_map.get(c, "其他"),
                "meaning": _FACTOR_MEANING.get(nm, ""),
                "shap": round(shap_v, 6),
                "shap_pct": round(shap_v * 100, 4),
            })
        ind = pinfo.get("industry")
        if not ind:
            raw_ind = sub_reset.iloc[int(pos)].get("行业类型")
            ind = None if pd.isna(raw_ind) else str(raw_ind)
        picks.append({
            "code": code,
            "name": pinfo.get("name") or names.get(code, ""),
            "industry": ind,
            "pred": pinfo.get("pred"),
            "pred_raw": round(float(pred[int(pos)]), 6),
            "shap_sum": round(float(shap_i.sum()), 6),
            "top3": top3,
            "top_factors": top_factors,
        })
    return {"index": index, "hold_date": hold_date, "signal_date": str(sig.date()),
            "cohort_date": cohort["cohort_date"], "n_stocks": int(len(sub)),
            "intercept": intercept, "baseline": round(baseline, 6),
            "n_factors": len(cols), "model_type": "xgb" if is_xgb else "linear",
            "picks": picks}


_KLINE_CACHE = {}
_KLINE_LOCK = threading.Lock()
_KLINE_PARQUET_MIN_BYTES = 50 * 1024 * 1024    # 超过此大小的行情 CSV 走 parquet 缓存 (全A 5.6GB: 55s → 1.3s)


def _kline_df_for(key: str, path: str):
    """取行情表缓存（线程安全）: 命中直接返回; 未命中则加锁加载, 防止多线程并发重复读同一个几 GB 的 CSV."""
    df = _KLINE_CACHE.get(key)
    if df is not None:
        return df
    with _KLINE_LOCK:
        df = _KLINE_CACHE.get(key)       # 双重检查: 等锁期间可能已被别的线程加载好
        if df is None:
            df = _load_kline_df(path)
            _KLINE_CACHE[key] = df
    return df


def _kline_parquet_path(path: str) -> str:
    return path + ".kline.parquet"


def _load_kline_df(path):
    """读取行情 CSV → 仅保留 K 线所需列, 并新增 code6 (6 位纯数字代码) 便于匹配.

    日期列兼容 'dt' (行情主列) 与 '时间' 两种命名.
    大文件 (全 A 股, 5.6GB / 1700 万行) 首次抽取后存成 parquet 旁路缓存 {csv}.kline.parquet,
    之后按源 CSV 的 mtime 自动失效重建; 加载时间 55s → ~1.3s."""
    hdr = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    date_col = "dt" if "dt" in hdr else "时间"
    cols = ["代码", "简称", date_col, "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)", "成交量(万股)"]
    src_mtime = os.path.getmtime(path)
    pq = _kline_parquet_path(path)
    use_pq = os.path.getsize(path) >= _KLINE_PARQUET_MIN_BYTES
    if use_pq and os.path.exists(pq) and os.path.getmtime(pq) >= src_mtime:
        try:
            df = pd.read_parquet(pq)
        except Exception:
            df = None
        if df is not None:
            return df
    df = pd.read_csv(path, usecols=cols, encoding="utf-8-sig", dtype={"代码": "string", "简称": "string"})
    df = df.rename(columns={date_col: "dt"})
    df["dt"] = pd.to_datetime(df["dt"].astype(str).str[:10])
    df["code6"] = df["代码"].astype(str).str[:6]
    df = df.sort_values(["代码", "dt"]).reset_index(drop=True)
    if use_pq:
        try:
            df.to_parquet(pq, index=False, compression="zstd")
        except Exception as e:      # 缓存写失败不影响服务, 下次再试
            print(f"[kline] parquet 缓存写入失败 {pq}: {e}")
    return df


def _kline_from_df(df, code, days, index):
    """从行情表中取单只股票近 N 日 → K线 + 成交量 + MACD. 找不到返回 None."""
    code = str(code)
    sub = df[(df["code6"] == code[:6])].copy()
    if len(sub) == 0:
        return None
    sub = sub.sort_values("dt").tail(int(days)).reset_index(drop=True)
    close = sub["收盘价(元)"].astype(float)
    # MACD 用 pandas ewm(adjust=False) 计算, 与同花顺/通达信一致
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    bar = 2 * (dif - dea)
    name = str(sub["简称"].iloc[-1]) if "简称" in sub.columns and pd.notna(sub["简称"].iloc[-1]) else ""
    kline = []
    for i in range(len(sub)):
        kline.append({
            "dt": sub["dt"].iloc[i].strftime("%Y-%m-%d"),
            "open": round(float(sub["开盘价(元)"].iloc[i]), 4),
            "high": round(float(sub["最高价(元)"].iloc[i]), 4),
            "low": round(float(sub["最低价(元)"].iloc[i]), 4),
            "close": round(float(close.iloc[i]), 4),
            "vol": round(float(sub["成交量(万股)"].iloc[i]), 2),
            "pct": round(float(close.iloc[i] / close.iloc[i - 1] - 1) * 100, 3) if i > 0 and close.iloc[i - 1] > 0 else 0.0,
        })
    macd = []
    for i in range(len(sub)):
        macd.append({
            "dt": sub["dt"].iloc[i].strftime("%Y-%m-%d"),
            "dif": round(float(dif.iloc[i]), 4),
            "dea": round(float(dea.iloc[i]), 4),
            "bar": round(float(bar.iloc[i]), 4),
        })
    return {
        "code": code, "name": name, "index": index, "days": int(days),
        "kline": kline, "macd": macd,
    }


def get_stock_kline(index, code, days):
    """返回单只股票近 N 个交易日的 K 线 + 成交量 + MACD(DIF/DEA/柱)。

    先查当前股票池 data/{index}_jq/{index}_jq_stock_daily.csv；池内没有（如同花顺概念票不在沪深300 里）
    则回退到全 A 股 data/csi_all_jq/csi_all_jq_stock_daily.csv。
    代码按 6 位纯数字匹配（行情文件里是 000001.SZ 这类带后缀格式）。
    MACD 用 pandas ewm(adjust=False) 计算，与同花顺/通达信一致。"""
    path = os.path.join(ROOT, "data", f"{index}_jq", f"{index}_jq_stock_daily.csv")
    if os.path.exists(path):
        res = _kline_from_df(_kline_df_for(index, path), code, days, index)
        if res is not None:
            return res
    # 回退: 全 A 股行情
    all_path = os.path.join(ROOT, "data", "csi_all_jq", "csi_all_jq_stock_daily.csv")
    if not os.path.exists(all_path):
        return {"error": "stock not found", "code": code, "index": index,
                "hint": f"{path} 与全A行情均无此股票"}
    res = _kline_from_df(_kline_df_for("csi_all", all_path), code, days, "csi_all")
    if res is None:
        return {"error": "stock not found", "code": code, "index": index}
    return res


_PRED_CACHE = {}

# predict 自愈：CSV 落后于因子缓存时后台重算（防止补数后末端文件过期）
_PRED_SYNC = {"running": False, "last_trigger": None, "error": None, "finished_at": None}


def predict_stale(index: str) -> bool:
    """predict CSV 的最后一个信号日收益全空，但因子缓存 future_return 已覆盖该日
    → CSV 比原料旧，需要重算。数据不足时返回 False（不误报）。"""
    try:
        import pandas as pd
        fname = "predict_linear.csv" if index == "csi800" else f"predict_{index}_linear.csv"
        path = os.path.join(ROOT, "data", "predict", fname)
        if not os.path.exists(path):
            return False
        df = pd.read_csv(path, usecols=["dt", "第二天真实收益率"], encoding="utf-8-sig")
        df["dt"] = pd.to_datetime(df["dt"].astype(str).str[:10])
        last_sig = df["dt"].max()
        last = df[df["dt"] == last_sig]
        ret_col = "第二天真实收益率"
        if ret_col not in df.columns or last[ret_col].notna().any():
            return False  # 末日收益已有 → 不旧
        cache = os.path.join(ROOT, f"factor_cache_{index}", "factor_values.parquet")
        if not os.path.exists(cache):
            return False
        fr = pd.read_parquet(cache, columns=["dt", "future_return"])
        fr["dt"] = pd.to_datetime(fr["dt"].astype(str).str[:10])
        hit = fr[fr["dt"] == last_sig]["future_return"]
        return bool(hit.notna().any())  # 缓存有该日收益 → CSV 确实落后
    except Exception:
        return False


def _predict_sync_job(index: str):
    """后台重算 predict CSV（与 viz 更新流水线第 7 步同一条命令）。"""
    global _PRED_CACHE
    fg = os.path.join(ROOT, "factor_gen")
    cmd = [_PY, "factor_predict.py", "--top", "5", "--start-date", "2025-01-01",
           "--end-date", "2026-12-31", "--vol-lambda", "0", "--future-days", "1",
           "--universe", index, "--out", f"data/predict/predict_{index}_linear.csv"]
    _pipeline_log(f"predict 自愈重算开始 ({index})")
    try:
        proc = subprocess.Popen(cmd, cwd=fg, env=_jq_env(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            sys.stderr.write(line + "\n")
            sys.stderr.flush()
        rc = proc.wait()
    except Exception as e:  # noqa: BLE001
        rc = -1
        _PRED_SYNC["error"] = str(e)
    _PRED_SYNC.update({"running": False, "error": None if rc == 0 else f"exit={rc}",
                       "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
    if rc == 0:
        _PRED_CACHE.pop(index, None)   # 强制下次重读 CSV
        _pipeline_log(f"predict 自愈完成 ({index})，前端刷新即可见")


def trigger_predict_sync(index: str) -> dict:
    if _PRED_SYNC["running"]:
        return {"ok": True, "running": True}
    if not predict_stale(index):
        return {"ok": True, "running": False, "stale": False}
    _PRED_SYNC.update({"running": True, "error": None,
                       "last_trigger": datetime.datetime.now().isoformat(timespec="seconds")})
    threading.Thread(target=_predict_sync_job, args=(index,), daemon=True).start()
    return {"ok": True, "running": True, "stale": True}


def get_model_picks(index, date):
    """读取 data/predict/predict_<index>_linear.csv，返回"前一日收盘后预测、当日(D)持仓"的前5只股票。
    即 predict csv 中 dt = D 的前一交易日(信号日) 的 5 只选股，其第二天真实收益 = D 当日实际涨幅。"""
    fname = "predict_linear.csv" if index == "csi800" else f"predict_{index}_linear.csv"
    path = os.path.join(ROOT, "data", "predict", fname)
    if not os.path.exists(path):
        return {"error": "no predict file", "path": path}
    mtime = os.path.getmtime(path)
    cached = _PRED_CACHE.get(index)
    if cached is None or cached.get("mtime") != mtime:
        df = pd.read_csv(path)
        df["dt"] = pd.to_datetime(df["dt"])
        _PRED_CACHE[index] = {"df": df, "mtime": mtime}
    df = _PRED_CACHE[index]["df"]
    D = pd.Timestamp(date)
    dates = sorted(df["dt"].unique())
    # 信号日 = 当日 D 的前一交易日（< D 的最大日期）
    sig = None
    for d in dates:
        if d < D:
            sig = d
        else:
            break
    if sig is None:
        return {"error": "no prior signal date", "date": date}
    # 自愈：CSV 落后于因子缓存（补数后没重跑预测）时后台自动重算，前端下次读取即恢复
    stale = predict_stale(index)
    if stale:
        trigger_predict_sync(index)
    sub = df[df["dt"] == sig].copy()
    sub = sub.sort_values("predicted_future_return", ascending=False).head(5)
    # 收益列兼容: --future-days 1 生成 第二天真实收益率, >1 生成 未来N日真实收益率
    ret_col = "第二天真实收益率" if "第二天真实收益率" in df.columns else next(
        (c for c in df.columns if str(c).endswith("日真实收益率")), None)
    picks = []
    for _, r in sub.iterrows():
        picks.append({
            "code": str(r["代码"]),
            "name": str(r.get("股票名称", "")),
            "industry": None if pd.isna(r.get("行业类型")) else str(r.get("行业类型")),
            "pred": None if pd.isna(r["predicted_future_return"]) else round(float(r["predicted_future_return"]) * 100, 3),
            "ret": None if (ret_col is None or pd.isna(r[ret_col])) else round(float(r[ret_col]) * 100, 3),
            "mcap": None if pd.isna(r.get("总市值(万元)")) else round(float(r.get("总市值(万元)")), 0),
        })
    rets = [p["ret"] for p in picks if p["ret"] is not None]
    port_ret = round(sum(rets) / len(rets), 3) if rets else None
    return {"index": index, "hold_date": str(D.date()), "signal_date": str(sig.date()),
            "ret_col": ret_col, "n": len(picks), "portfolio_ret": port_ret, "picks": picks,
            "predict_syncing": bool(stale or _PRED_SYNC["running"])}


# ---------------------------------------------------------------------------
# 数据更新流水线（后台单例）：点击前端"更新数据"按钮触发
# 按当前 universe 跑 9 步：聚宽日频/指数/基本面/panel → alpha → cache → predict
# → 沪深300情绪 → 大盘择时报告
# ---------------------------------------------------------------------------
_UPDATE_LOCK = threading.Lock()
_UPDATE_JOB = {
    "running": False, "index": None, "step": "", "step_i": 0, "n_steps": 9,
    "log": [], "done": False, "error": None,
    "started_at": None, "finished_at": None,
}


def _jq_env() -> dict:
    """继承当前 env + JQ 凭据（读 jq_credentials.local.env，环境变量优先）。"""
    sys.path.insert(0, os.path.join(ROOT, "data_daily"))
    try:
        from jq_common import load_jq_credentials  # noqa: E402
        load_jq_credentials()
    except Exception:
        pass
    env = os.environ.copy()
    env["JQ_USER"] = env.get("JQ_USER", "")
    env["JQ_PASSWORD"] = env.get("JQ_PASSWORD", "")
    py_bin = os.path.dirname(os.path.abspath(_PY))
    env["PATH"] = py_bin + os.pathsep + env.get("PATH", "")
    env["INDUSTRY_SOURCE"] = env.get("INDUSTRY_SOURCE", "sw")
    return env


def _pipeline_log(msg: str) -> None:
    """流水线日志：打到运行 server.py 的终端，并写入 _UPDATE_JOB 供前端轮询。"""
    line = f"[update {datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    with _UPDATE_LOCK:
        _UPDATE_JOB["log"].append(line)


def _run_update_step(name: str, cmd: list, cwd: str, env: dict) -> int:
    """跑一步并实时把 stdout/stderr 打到终端（不再 capture 吞掉）。"""
    _pipeline_log(f"{name} 开始")
    _pipeline_log(f"  cmd={' '.join(cmd)}")
    _pipeline_log(f"  cwd={cwd}")
    try:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
    except Exception as e:  # noqa: BLE001
        _pipeline_log(f"{name} 启动失败: {e}")
        return -1
    assert proc.stdout is not None
    for raw in proc.stdout:
        text = raw.rstrip("\n")
        sys.stderr.write(text + "\n")
        sys.stderr.flush()
        with _UPDATE_LOCK:
            _UPDATE_JOB["log"].append(text)
    rc = proc.wait()
    _pipeline_log(f"{name} exit={rc}")
    return rc


def _update_pipeline(index: str):
    """后台线程：对指定 universe 跑盘后 9 步流水线，更新到最新交易日。"""
    fg = os.path.join(ROOT, "factor_gen")
    today = datetime.date.today().strftime("%Y-%m-%d")
    dargs = ["--start", today, "--end", today]  # 等价 steps.py 的 today=True
    sent_days = os.environ.get("JQ_LAST_DAYS", "5")
    steps = [
        ("1/9 拉取聚宽日频行情", [_PY, "data_daily/jqdata_daily.py"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("2/9 拉取指数行情", [_PY, "data_daily/jq_index_daily.py", "--append"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("3/9 拉取基本面", [_PY, "data_daily/jq_stock_fundamentals.py"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("4/9 合并 panel", [_PY, "data_daily/jq_stock_daily.py", "--source", "jq-daily", "--append"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("5/9 增量计算 alpha191", [_PY, "run_alphas191_incremental.py", "--workers", "6", "--alpha-from-cache", "--universe", index], fg, _jq_env()),
        ("6/9 更新因子缓存", [_PY, "factor_cache_update.py", "--dates", "latest", "--workers", "6", "--universe", index], fg, _jq_env()),
        ("7/9 收益预测", [_PY, "factor_predict.py", "--top", "5", "--start-date", "2025-01-01", "--end-date", "2026-12-31", "--vol-lambda", "0", "--future-days", "1", "--universe", index, "--out", f"data/predict/predict_{index}_linear.csv"], fg, _jq_env()),
        ("8/9 拉取沪深300情绪指标", [_PY, "data_daily/jq_sentiment_daily.py", "--universe", "csi300", "--last-days", sent_days], ROOT, _jq_env()),
        ("9/9 刷新大盘择时报告", [_PY, "scripts/regen_echarts_report.py"], ROOT, _jq_env()),
    ]
    with _UPDATE_LOCK:
        _UPDATE_JOB.update({
            "running": True, "index": index, "step": steps[0][0], "step_i": 0,
            "n_steps": len(steps), "log": [], "done": False, "error": None,
            "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "finished_at": None,
        })
    _pipeline_log(f"开始更新 {index}  python={_PY}")
    for i, (name, cmd, cwd, env) in enumerate(steps):
        with _UPDATE_LOCK:
            _UPDATE_JOB["step"] = name
            _UPDATE_JOB["step_i"] = i
        rc = _run_update_step(name, cmd, cwd, env)
        if rc != 0:
            with _UPDATE_LOCK:
                _UPDATE_JOB.update({
                    "running": False, "done": True,
                    "error": f"{name} 失败 (exit={rc})",
                    "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                })
            _pipeline_log(f"流水线中止: {name} exit={rc}")
            return
    # 完成：清掉该 index 的内存缓存，使后续请求重新读盘
    global _SUMMARY
    _PRED_CACHE.pop(index, None)
    _KLINE_CACHE.pop(index, None)
    _KLINE_CACHE.pop("csi_all", None)   # 全 A 回退源也可能被 csi_all 流水线重写
    _PARQUETS.pop(index, None)   # parquet 已被重写，强制下次重载（mtime 检测也会兜底）
    _DATES_CACHE.pop(index, None)
    _SUMMARY = None
    with _UPDATE_LOCK:
        _UPDATE_JOB.update({
            "running": False, "done": True, "error": None, "step": "完成",
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        })
    _pipeline_log(f"更新完成 {index}")


# ---------------------------------------------------------------------------
# live_daemon / live_pipeline 远程控制（viz「实盘控制」页）
#   GET /api/live/daemon_start       -> 后台线程启动 live_daemon.py（常驻）
#   GET /api/live/daemon_stop        -> 终止 daemon（SIGTERM 进程组）
#   GET /api/live/daemon_status      -> 运行状态 + 尾部日志
#   GET /api/live/pipeline?mode=xxx  -> 手动跑一次 live_pipeline.sh <mode>
#   GET /api/live/job_status         -> 手动 pipeline 进度
#   GET /api/live/kill_switch        -> 查询/设置急停（set=0 急停 / set=1 恢复）
# ---------------------------------------------------------------------------
_LIVE_LOCK = threading.Lock()
_DAEMON_PROC: subprocess.Popen | None = None
_DAEMON_LOG: list[str] = []
_LIVE_JOB = {"running": False, "mode": None, "log": [], "error": None,
             "started_at": None, "finished_at": None, "rc": None}
KILL_SWITCH = os.path.join(ROOT, "data", "AUTO_TRADE")


def _live_env() -> dict:
    """daemon/pipeline 需要的环境：JQ 凭据 + conda python 在 PATH 前面。"""
    env = _jq_env()
    return env


def _tail(lst, n=40):
    return lst[-n:]


def daemon_start() -> dict:
    global _DAEMON_PROC, _DAEMON_LOG
    with _LIVE_LOCK:
        if _DAEMON_PROC is not None and _DAEMON_PROC.poll() is None:
            return {"ok": True, "running": True, "note": "daemon 已在运行"}
        if not os.path.isfile(os.path.join(ROOT, "live_daemon.py")):
            return {"ok": False, "error": "live_daemon.py 不存在"}
        _DAEMON_LOG = []
        try:
            _DAEMON_PROC = subprocess.Popen(
                [_PY, "live_daemon.py"],
                cwd=ROOT, env=_live_env(),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, start_new_session=True,
            )
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

        def _drain():
            assert _DAEMON_PROC is not None and _DAEMON_PROC.stdout
            for raw in _DAEMON_PROC.stdout:
                with _LIVE_LOCK:
                    _DAEMON_LOG.append(raw.rstrip("\n"))
                    del _DAEMON_LOG[:-400]

        threading.Thread(target=_drain, daemon=True).start()
        return {"ok": True, "running": True, "pid": _DAEMON_PROC.pid}


def daemon_stop() -> dict:
    global _DAEMON_PROC
    with _LIVE_LOCK:
        if _DAEMON_PROC is None or _DAEMON_PROC.poll() is not None:
            return {"ok": True, "running": False, "note": "daemon 未在运行"}
        pid = _DAEMON_PROC.pid
    # 在锁外发信号：terminate 可能阻塞等待子进程
    import signal as _signal
    import platform as _platform
    try:
        if _platform.system() == "Windows":
            _DAEMON_PROC.terminate()
        else:
            os.killpg(os.getpgid(pid), _signal.SIGTERM)
        try:
            _DAEMON_PROC.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if _platform.system() == "Windows":
                _DAEMON_PROC.kill()
            else:
                os.killpg(os.getpgid(pid), _signal.SIGKILL)
            _DAEMON_PROC.wait(timeout=5)
        return {"ok": True, "running": False, "pid": pid}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e), "pid": pid}


def daemon_status() -> dict:
    with _LIVE_LOCK:
        running = _DAEMON_PROC is not None and _DAEMON_PROC.poll() is None
        return {
            "running": running,
            "pid": _DAEMON_PROC.pid if running else None,
            "log": _tail(_DAEMON_LOG),
            "kill_switch_on": os.path.isfile(KILL_SWITCH) and
            open(KILL_SWITCH, encoding="utf-8").read().strip() == "0",
            "job": dict(_LIVE_JOB, log=_tail(_LIVE_JOB["log"])),
        }


def _run_pipeline_job(mode: str) -> None:
    global _LIVE_JOB
    env = _live_env()
    sh = os.path.join(ROOT, "live_pipeline.sh")
    with _LIVE_LOCK:
        _LIVE_JOB.update({"running": True, "mode": mode, "log": [], "error": None,
                          "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                          "finished_at": None, "rc": None})
    _pipeline_log(f"live_pipeline {mode} 开始（由 viz 触发）")
    try:
        proc = subprocess.Popen([sh, mode], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
    except Exception as e:  # noqa: BLE001
        with _LIVE_LOCK:
            _LIVE_JOB.update({"running": False, "error": str(e),
                              "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
        return
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
        with _LIVE_LOCK:
            _LIVE_JOB["log"].append(line)
            del _LIVE_JOB["log"][:-600]
    rc = proc.wait()
    with _LIVE_LOCK:
        _LIVE_JOB.update({"running": False, "rc": rc,
                          "error": None if rc == 0 else f"exit={rc}",
                          "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
    _pipeline_log(f"live_pipeline {mode} exit={rc}")


# ---------------------------------------------------------------------------
# 策略回测报告重算（viz「策略回测」页的一键更新按钮）
#   GET /api/bt_report/regen?index=csi300 -> 后台线程跑 factor_gen/_bt_demo.py
#   GET /api/bt_report/status            -> 进度 + 尾部日志
# 产物: data/sim_bt_demo/bt_demo_{index}_report.html（/bt_report 页 iframe 直接读它）
# ---------------------------------------------------------------------------
_BT_JOB_LOCK = threading.Lock()
_BT_JOB = {"running": False, "index": None, "log": [], "error": None, "rc": None,
           "started_at": None, "finished_at": None}


def _run_bt_regen(index: str) -> None:
    """后台跑 _bt_demo.py（内存直算选股+回测+生成QMT风格报表），日志收进 _BT_JOB。"""
    global _BT_JOB
    env = _live_env()
    script = os.path.join(ROOT, "factor_gen", "_bt_demo.py")
    with _BT_JOB_LOCK:
        _BT_JOB.update({"running": True, "index": index, "log": [], "error": None, "rc": None,
                        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        "finished_at": None})
    _pipeline_log(f"bt_report 重算开始 {index}（由 viz 触发）")
    try:
        proc = subprocess.Popen([sys.executable, script],
                                cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
    except Exception as e:  # noqa: BLE001
        with _BT_JOB_LOCK:
            _BT_JOB.update({"running": False, "error": str(e),
                            "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
        return
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
        with _BT_JOB_LOCK:
            _BT_JOB["log"].append(line)
            del _BT_JOB["log"][:-400]
    rc = proc.wait()
    with _BT_JOB_LOCK:
        _BT_JOB.update({"running": False, "rc": rc,
                        "error": None if rc == 0 else f"exit={rc}",
                        "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
    _pipeline_log(f"bt_report 重算 exit={rc}")


def bt_report_regen(index: str) -> dict:
    if index not in INDICES:
        return {"ok": False, "error": f"未知 index: {index}"}
    with _BT_JOB_LOCK:
        if _BT_JOB["running"]:
            return {"ok": False, "busy": True, "index": _BT_JOB["index"]}
    threading.Thread(target=_run_bt_regen, args=(index,), daemon=True).start()
    return {"ok": True, "started": True, "index": index}


def bt_report_status() -> dict:
    with _BT_JOB_LOCK:
        return dict(_BT_JOB, log=_tail(_BT_JOB["log"], 60))


def pipeline_run(mode: str) -> dict:
    if mode not in ("daily", "buy", "sell", "status", "ping", "test_order"):
        return {"ok": False, "error": f"未知 mode: {mode}"}
    with _LIVE_LOCK:
        if _LIVE_JOB["running"]:
            return {"ok": False, "busy": True, "mode": _LIVE_JOB["mode"]}
    threading.Thread(target=_run_pipeline_job, args=(mode,), daemon=True).start()
    return {"ok": True, "started": True, "mode": mode}


def kill_switch(set_to: str | None) -> dict:
    os.makedirs(os.path.dirname(KILL_SWITCH), exist_ok=True)
    if set_to is None:
        on = os.path.isfile(KILL_SWITCH) and open(KILL_SWITCH, encoding="utf-8").read().strip() == "0"
        return {"on": on}
    if set_to not in ("0", "1"):
        return {"ok": False, "error": "set 只能是 0(急停) 或 1(恢复)"}
    with open(KILL_SWITCH, "w", encoding="utf-8") as f:
        f.write(set_to)
    on = set_to == "0"
    _pipeline_log(f"急停开关 → {'开（不下单）' if on else '关（恢复自动）'}（viz 触发）")
    return {"ok": True, "on": on}


# ---------------------------------------------------------------------------
# 市场雷达（JQ 扩展数据集）刷新（viz「市场雷达」页）
#   GET /api/jq_extra/refresh -> 后台线程跑 fetch_jq_extra.py 增量 + build_jq_extra_dashboard.py
#   GET /api/jq_extra/status  -> 进度 + 尾部日志
# 产物: data/jq_extra/jq_extra_dashboard.html（/jq_extra 页 iframe 直接读它）
# ---------------------------------------------------------------------------
_JQX_LOCK = threading.Lock()
_JQX_JOB = {"running": False, "log": [], "error": None, "rc": None,
            "started_at": None, "finished_at": None}


def _run_jqx_refresh() -> None:
    """后台跑 jq 扩展数据集增量抓取 + 重建市场雷达页面，日志收进 _JQX_JOB。"""
    global _JQX_JOB
    env = _live_env()
    fetch = os.path.join(ROOT, "scripts", "fetch_jq_extra.py")
    ingest = os.path.join(ROOT, "scripts", "ingest_ths_concept.py")
    build = os.path.join(ROOT, "scripts", "build_jq_extra_dashboard.py")
    # 1) 同花顺概念导出消化(若有新导出; 无更新秒级跳过);
    # 2) 增量抓取(daily+weekly 全组, 各数据集自带断点续传; 概念已停抓, 成分走 THS 导出);
    # 3) 重建报表
    cmds = [
        ["同花顺概念导入", [_PY, ingest]],
        ["抓取增量", [_PY, fetch, "--datasets", "billboard,mt_total,hk_top10,hk_quota,ah_comp,exchange_trade,link_rate,const_change,concept_perf"]],
        ["重建报表", [_PY, build]],
    ]
    with _JQX_LOCK:
        _JQX_JOB.update({"running": True, "log": [], "error": None, "rc": None,
                         "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                         "finished_at": None})
    _pipeline_log("市场雷达刷新开始（由 viz 触发）")
    rc = 0
    try:
        for name, cmd in cmds:
            with _JQX_LOCK:
                _JQX_JOB["log"].append(f"===== {name} =====")
            try:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1)
            except Exception as e:  # noqa: BLE001
                with _JQX_LOCK:
                    _JQX_JOB.update({"running": False, "error": str(e),
                                     "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
                return
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
                with _JQX_LOCK:
                    _JQX_JOB["log"].append(line)
                    del _JQX_JOB["log"][:-600]
            rc = proc.wait() or rc
    finally:
        with _JQX_LOCK:
            _JQX_JOB.update({"running": False, "rc": rc,
                             "error": None if rc == 0 else f"exit={rc}",
                             "finished_at": datetime.datetime.now().isoformat(timespec="seconds")})
    _pipeline_log(f"市场雷达刷新 exit={rc}")


def jq_extra_refresh() -> dict:
    with _JQX_LOCK:
        if _JQX_JOB["running"]:
            return {"ok": False, "busy": True}
    threading.Thread(target=_run_jqx_refresh, daemon=True).start()
    return {"ok": True, "started": True}


def jq_extra_status() -> dict:
    with _JQX_LOCK:
        return dict(_JQX_JOB, log=_tail(_JQX_JOB["log"], 60))


# ---------------------------------------------------------------------------
# THS 竞价选股每日明细页（进攻池 × 反转 · 严格Top5 · 高开>1%才买）
#   GET /api/ths_auction/dates   -> 可用日期列表
#   GET /api/ths_auction/day?date=YYYY-MM-DD -> 当日选股 + 因子 + 模型信息
#   GET /api/ths_auction/summary -> 回测汇总 + 资金曲线 + 逐次重训因子名单
# 产物: data/jq_extra/ths_auction_detail.json（export_ths_auction_detail.py 生成）
# ---------------------------------------------------------------------------
_THS_AUC_CACHE: dict = {"mtime": None, "data": None}


def _ths_auc_data() -> dict | None:
    path = os.path.join(ROOT, "data", "jq_extra", "ths_auction_detail.json")
    if not os.path.exists(path):
        return None
    mt = os.path.getmtime(path)
    if _THS_AUC_CACHE["data"] is None or _THS_AUC_CACHE["mtime"] != mt:
        with open(path, encoding="utf-8") as f:
            _THS_AUC_CACHE["data"] = json.load(f)
        _THS_AUC_CACHE["mtime"] = mt
    return _THS_AUC_CACHE["data"]


def ths_auction_dates() -> dict:
    d = _ths_auc_data()
    if d is None:
        return {"error": "no ths_auction_detail.json (先跑 scripts/export_ths_auction_detail.py)"}
    days = d.get("days") or []
    return {"dates": [x["date"] for x in days], "summary": d.get("summary", {})}


def ths_auction_day(date: str) -> dict:
    d = _ths_auc_data()
    if d is None:
        return {"error": "no ths_auction_detail.json"}
    days = d.get("days") or []
    rec = next((x for x in days if x["date"] == date), None)
    if rec is None:
        return {"error": f"no detail for {date}"}
    rec = dict(rec)
    # 附上当日模型的三道闸信息（如有）
    md = rec.get("model_date")
    models = d.get("models") or []
    mi = next((x for x in models if x.get("model_date") == md), None)
    if mi:
        rec["model_info"] = {k: mi.get(k) for k in
                             ("model_date", "train_days", "train_rows", "n_g1", "n_g2", "n_g3",
                              "factors", "weights", "intercept")}
    rec["factor_desc"] = d.get("factor_desc", {})
    return rec


def ths_auction_summary() -> dict:
    d = _ths_auc_data()
    if d is None:
        return {"error": "no ths_auction_detail.json"}
    return {"summary": d.get("summary", {}), "models": d.get("models", []),
            "factor_desc": d.get("factor_desc", {})}


_CONCEPT_MEMBERS_CACHE: dict = {"path": None, "mtime": None, "df": None}
_CONCEPT_PX_CACHE: dict = {"mtime": None, "pct": None, "dates": None, "paused": None,
                           "names": None, "ready": False}


def _concept_px_cache() -> dict:
    """market_concept_stock_daily.csv → 预透视涨跌矩阵缓存(按 mtime 失效)。

    首次调用 ~1.5s 读入并透视(536日 x 5267股), 之后任意 date/code 查询 <1ms,
    避免每次点击弹窗都全量重读 91MB csv。"""
    c = _CONCEPT_PX_CACHE
    px_p = os.path.join(ROOT, "data", "jq_extra", "market_concept_stock_daily.csv")
    mt = os.path.getmtime(px_p)
    if c["ready"] and c["mtime"] == mt:
        return c
    import pandas as pd
    df = pd.read_csv(px_p, encoding="utf-8-sig",
                     usecols=["date", "jq_code", "close", "paused"],
                     dtype={"date": "string", "jq_code": "string"},
                     parse_dates=["date"])
    close = df.pivot(index="date", columns="jq_code", values="close")
    pct = (close / close.shift(1) - 1) * 100          # 全表向量化算日涨跌%
    c.update(mtime=mt,
             pct=pct.round(2),
             dates=close.index,
             paused=df.drop_duplicates(["date", "jq_code"]).set_index(["date", "jq_code"])["paused"],
             names=None, ready=True)
    return c


def _concept_names() -> dict:
    """6位代码 → 股票简称 (stock_main_business.csv 键带 .SZ/.SH 后缀, 统一转出)。"""
    c = _CONCEPT_PX_CACHE
    if c["names"] is not None:
        return c["names"]
    name_map = {}
    names_p = os.path.join(ROOT, "data", "stock_main_business.csv")
    if os.path.exists(names_p):
        nm = pd.read_csv(names_p, usecols=["代码", "股票简称"], encoding="utf-8-sig",
                         dtype=str).drop_duplicates("代码")
        name_map = {str(k)[:6]: v for k, v in zip(nm["代码"], nm["股票简称"])}
    c["names"] = name_map
    return name_map


def concept_members_on_date(code: str, date: str, src: str = "") -> dict:
    """市场雷达热力图下钻: 某概念在某交易日的成分股涨跌排行。

    成分默认 data/ths_concept/concept_members_latest.csv(同花顺最新周快照, 慢变);
    src="jq" → 用聚宽旧成分表 concept_members_latest.csv(存档热力图下钻)。
    涨跌走预透视缓存(market_concept_stock_daily.csv, 聚宽全A: 北交所无行情自动沉底)。
    date 为空 = 最新交易日。"""
    import pandas as pd
    if src == "jq":
        mem_p = os.path.join(ROOT, "data", "jq_extra", "concept_members_latest.csv")
        if not os.path.exists(mem_p):
            return {"ok": False, "error": "聚宽概念成分存档不存在"}
    else:
        mem_p = os.path.join(ROOT, "data", "ths_concept", "concept_members_latest.csv")
        if not os.path.exists(mem_p):
            return {"ok": False, "error": "概念成分数据未生成（先跑 scripts/ingest_ths_concept.py）"}
    # 成分表缓存(慢变, 按 path+mtime 失效: THS/聚宽两张成分表各自缓存切换)
    mt = os.path.getmtime(mem_p)
    if (_CONCEPT_MEMBERS_CACHE["df"] is None or _CONCEPT_MEMBERS_CACHE["path"] != mem_p
            or _CONCEPT_MEMBERS_CACHE["mtime"] != mt):
        df = pd.read_csv(mem_p, encoding="utf-8-sig", usecols=["concept_code", "jq_code"],
                         dtype=str).drop_duplicates(["concept_code", "jq_code"])
        _CONCEPT_MEMBERS_CACHE.update(path=mem_p, mtime=mt, df=df)
    mem = _CONCEPT_MEMBERS_CACHE["df"]
    members = mem[mem["concept_code"] == code]["jq_code"].tolist()
    if not members:
        return {"ok": False, "error": f"概念 {code} 无成分"}

    px = _concept_px_cache()
    pct = px["pct"]
    day = pd.Timestamp(date) if date else px["dates"][-1]
    day = day.normalize()
    if day not in px["dates"]:
        # 概念指数日历与个股行情日历可能差 1~2 天(THS 导出先于聚宽回补),
        # 回退到 ≤ 所选日期的最近交易日, 与"看最近可得快照"意图一致
        earlier = px["dates"][px["dates"] <= day]
        if len(earlier) == 0:
            return {"ok": False, "error": f"{day.date()} 无行情数据"}
        day = earlier[-1]
    names = _concept_names()
    day_pct = pct.loc[day]
    day_idx = pct.index.get_loc(day)
    prev_paused = px["paused"].xs(px["dates"][day_idx - 1]) if day_idx > 0 else None
    rows = []
    for jq in members:
        disp = jq[:6]
        v = day_pct.get(jq)
        was_paused = bool(prev_paused is not None and prev_paused.get(jq, 1) == 1)
        rows.append([disp, names.get(disp, disp),
                     None if pd.isna(v) or was_paused else float(v)])
    rows.sort(key=lambda r: (r[2] is None, -(r[2] or 0)))   # 停牌/无行情沉底
    up = sum(1 for r in rows if r[2] is not None and r[2] > 0)
    return {"ok": True, "date": str(day.date()), "code": code,
            "n_members": len(members), "n_traded": sum(1 for r in rows if r[2] is not None),
            "up": up, "rows": rows}


def start_update(index: str) -> dict:
    with _UPDATE_LOCK:
        if _UPDATE_JOB["running"]:
            return {"ok": False, "busy": True, "index": _UPDATE_JOB["index"],
                    "step": _UPDATE_JOB["step"]}
    if index not in INDICES:
        return {"ok": False, "error": f"未知 index: {index}"}
    t = threading.Thread(target=_update_pipeline, args=(index,), daemon=True)
    t.start()
    return {"ok": True, "started": True, "index": index}


def update_status() -> dict:
    with _UPDATE_LOCK:
        job = dict(_UPDATE_JOB)
        job["log"] = list(_UPDATE_JOB["log"])[-12:]
    return job


class Handler(BaseHTTPRequestHandler):
    def _send_bytes(self, code, body, ctype, cache="no-store", extra=None):
        ae = self.headers.get("Accept-Encoding", "") or ""
        head = {"Content-Type": ctype, "Access-Control-Allow-Origin": "*",
                "Cache-Control": cache}
        if extra:
            head.update(extra)
        if "gzip" in ae and len(body) > 1024:
            body = gzip.compress(body)
            head["Content-Encoding"] = "gzip"
        head["Content-Length"] = str(len(body))
        self.send_response(code)
        for k, v in head.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_raw(self, code, body, ctype, cache="no-store", extra=None):
        """发送已就绪的字节（不再二次 gzip），用于复用缓存的 gzip 字节。"""
        head = {"Content-Type": ctype, "Access-Control-Allow-Origin": "*",
                "Cache-Control": cache}
        if extra:
            head.update(extra)
        head["Content-Length"] = str(len(body))
        self.send_response(code)
        for k, v in head.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self._send_bytes(code, body, "application/json; charset=utf-8", cache="no-store")

    def _file(self, path, ctype, cache="no-store"):
        if not os.path.exists(path):
            self.send_error(404)
            return
        ae = self.headers.get("Accept-Encoding", "") or ""
        use_gzip = "gzip" in ae
        mtime = os.path.getmtime(path)
        entry = _GZIP_FILE_CACHE.get(path)
        if entry and entry["mtime"] != mtime:
            entry = None
            _GZIP_FILE_CACHE.pop(path, None)
        if use_gzip:
            # 复用缓存的 gzip 字节（按 mtime 失效），避免每次对 13MB 的 ic_cache 重压
            if entry is None:
                raw = open(path, "rb").read()
                entry = {"mtime": mtime, "gz": gzip.compress(raw)}
                _GZIP_FILE_CACHE[path] = entry
            self._send_raw(200, entry["gz"], ctype, cache=cache,
                            extra={"Content-Encoding": "gzip"})
        else:
            body = open(path, "rb").read()
            self._send_bytes(200, body, ctype, cache=cache)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        p = u.path
        try:
            if p == "/" or p == "/index.html":
                self._file(os.path.join(HERE, "index.html"), "text/html; charset=utf-8")
            elif p.startswith("/app/") and p.endswith(".js"):
                # ES module 文件，no-cache 便于调试
                self._file(os.path.join(HERE, *p.split("/")[1:]), "application/javascript; charset=utf-8", cache="no-cache")
            elif p.startswith("/dist/"):
                # 生产构建产物（bundle.js / plotly.min.js / index.html）
                name = p[len("/dist/"):]
                if name.endswith(".js"):
                    self._file(os.path.join(HERE, "dist", name), "application/javascript; charset=utf-8", cache="public, max-age=3600")
                elif name.endswith(".html"):
                    self._file(os.path.join(HERE, "dist", name), "text/html; charset=utf-8", cache="no-cache")
                else:
                    self.send_error(404)
            elif p == "/plotly.min.js":
                self._file(os.path.join(HERE, "plotly.min.js"), "application/javascript; charset=utf-8", cache="public, max-age=86400, immutable")
            elif p.startswith("/data/"):
                name = p.split("/")[-1]
                self._file(os.path.join(DATA_DIR, name), "application/json; charset=utf-8")
            elif p == "/factor_dictionary" or p.startswith("/factor_dictionary?"):
                idx = q.get("index", ["csi300"])[0]
                dict_path = os.path.join(ROOT, "docs", f"factor_dictionary_{idx}.html")
                if os.path.exists(dict_path):
                    self._file(dict_path, "text/html; charset=utf-8", cache="no-cache")
                else:
                    msg = f"docs/factor_dictionary_{idx}.html not found. Generate it with scripts/factor_dictionary.py"
                    body = f"<html><body style='font-family:sans-serif;padding:40px;color:#555'><h2>Factor dictionary not generated for <b>{idx}</b></h2><p>{msg}</p></body></html>"
                    self._send_bytes(404, body.encode("utf-8"), "text/html; charset=utf-8")
            elif p == "/docs/assets/echarts.min.js":
                self._file(os.path.join(ROOT, "docs", "assets", "echarts.min.js"),
                           "application/javascript; charset=utf-8",
                           cache="public, max-age=86400, immutable")
            elif p == "/bt_report" or p.startswith("/bt_report?"):
                idx = q.get("index", ["csi300"])[0]
                report_path = os.path.join(ROOT, "data", "sim_bt_demo", f"bt_demo_{idx}_report.html")
                if os.path.exists(report_path):
                    self._file(report_path, "text/html; charset=utf-8", cache="no-cache")
                else:
                    body = (
                        "<html><body style='font-family:sans-serif;padding:40px;color:#555'>"
                        f"<h2>回测报告未生成（{idx}）</h2>"
                        "<p>先跑 <code>python3 factor_gen/_bt_demo.py</code> "
                        "或 <code>python3 scripts/qmt_style_report.py</code></p></body></html>"
                    )
                    self._send_bytes(404, body.encode("utf-8"), "text/html; charset=utf-8")
            elif p == "/sentiment_timing" or p.startswith("/sentiment_timing?"):
                # 大盘择时研究报告（echarts_report.html）
                report_path = os.path.join(ROOT, "docs", "sentiment_timing_study", "echarts_report.html")
                if os.path.exists(report_path):
                    self._file(report_path, "text/html; charset=utf-8", cache="no-cache")
                else:
                    msg = "docs/sentiment_timing_study/echarts_report.html not found."
                    body = f"<html><body style='font-family:sans-serif;padding:40px;color:#555'><h2>Sentiment timing report not generated</h2><p>{msg}</p></body></html>"
                    self._send_bytes(404, body.encode("utf-8"), "text/html; charset=utf-8")
            elif p == "/quantile_fwd1" or p.startswith("/quantile_fwd1?"):
                # 指标分位 → T+1日大盘涨跌幅（分位法）
                report_path = os.path.join(ROOT, "docs", "sentiment_timing_study", "quantile_fwd1_report.html")
                if os.path.exists(report_path):
                    self._file(report_path, "text/html; charset=utf-8", cache="no-cache")
                else:
                    msg = "docs/sentiment_timing_study/quantile_fwd1_report.html not found."
                    body = f"<html><body style='font-family:sans-serif;padding:40px;color:#555'><h2>Quantile report not generated</h2><p>{msg}</p></body></html>"
                    self._send_bytes(404, body.encode("utf-8"), "text/html; charset=utf-8")
            elif p == "/mb_diff_threshold" or p.startswith("/mb_diff_threshold?"):
                # 融资净买入占比 diff(MA20-MA60) 分位门控
                report_path = os.path.join(ROOT, "docs", "sentiment_timing_study", "mb_diff_threshold_report.html")
                if os.path.exists(report_path):
                    self._file(report_path, "text/html; charset=utf-8", cache="no-cache")
                else:
                    msg = "docs/sentiment_timing_study/mb_diff_threshold_report.html not found."
                    body = f"<html><body style='font-family:sans-serif;padding:40px;color:#555'><h2>Report not generated</h2><p>{msg}</p></body></html>"
                    self._send_bytes(404, body.encode("utf-8"), "text/html; charset=utf-8")
            elif p == "/api/factors":
                self._json(get_factors())
            elif p == "/api/summary":
                self._json(get_summary())
            elif p == "/api/ic":
                idx = q.get("index", ["csi300"])[0]
                self._file(os.path.join(DATA_DIR, f"ic_cache_{idx}.json"), "application/json; charset=utf-8")
            elif p == "/api/cross":
                idx = q.get("index", ["csi300"])[0]
                date = q.get("date", [""])[0]
                fac = q.get("factor", ["alpha046"])[0]
                self._json(api_cross(idx, date, fac))
            elif p == "/api/factor_group_returns":
                idx = q.get("index", ["csi300"])[0]
                fac = q.get("factor", [""])[0]
                freq = q.get("freq", ["W"])[0]
                top_pct = q.get("top_pct", ["0.2"])[0]
                self._json(api_factor_group_returns(idx, fac, freq, top_pct))
            elif p == "/api/dates":
                idx = q.get("index", ["csi300"])[0]
                self._json(api_dates(idx))
            elif p == "/api/rolling":
                idx = q.get("index", ["csi300"])[0]
                model = q.get("model", [None])[0] or None
                self._json(get_rolling(idx, model))
            elif p == "/api/model_picks":
                idx = q.get("index", ["csi300"])[0]
                date = q.get("date", [""])[0]
                self._json(get_model_picks(idx, date))
            elif p == "/api/healthy_factors":
                idx = q.get("index", ["csi300"])[0]
                date = q.get("date", [""])[0]
                model = q.get("model", [None])[0] or None
                self._json(get_healthy_factors(idx, date, model))
            elif p == "/api/shap":
                idx = q.get("index", ["csi300"])[0]
                date = q.get("date", [""])[0]
                model = q.get("model", [None])[0] or None
                self._json(get_shap(idx, date, model))
            elif p == "/api/stock_kline":
                idx = q.get("index", ["csi300"])[0]
                code = q.get("code", [""])[0]
                days = int(q.get("days", ["120"])[0])
                self._json(get_stock_kline(idx, code, days))
            elif p == "/api/update_data":
                idx = q.get("index", ["csi300"])[0]
                self._json(start_update(idx))
            elif p == "/api/update_status":
                self._json(update_status())
            elif p == "/api/live/daemon_start":
                self._json(daemon_start())
            elif p == "/api/live/daemon_stop":
                self._json(daemon_stop())
            elif p == "/api/live/daemon_status":
                self._json(daemon_status())
            elif p == "/api/live/pipeline":
                mode = q.get("mode", [""])[0]
                self._json(pipeline_run(mode))
            elif p == "/api/live/job_status":
                self._json(daemon_status()["job"])
            elif p == "/api/bt_report/regen":
                idx = q.get("index", ["csi300"])[0]
                self._json(bt_report_regen(idx))
            elif p == "/api/bt_report/status":
                self._json(bt_report_status())
            elif p == "/api/report_json":
                from viz_report_extract import extract_report_json
                src = q.get("src", [""])[0]
                index = q.get("index", ["csi300"])[0]
                universe = q.get("universe", [index])[0]
                ok, data = extract_report_json(src, index=index, universe=universe)
                if ok:
                    self._json(data)
                else:
                    self._json({"error": data}, code=404)
            elif p == "/api/jq_extra/refresh":
                self._json(jq_extra_refresh())
            elif p == "/api/jq_extra/status":
                self._json(jq_extra_status())
            elif p == "/api/ths_auction/dates":
                self._json(ths_auction_dates())
            elif p == "/api/ths_auction/day":
                self._json(ths_auction_day(q.get("date", [""])[0]))
            elif p == "/api/ths_auction/summary":
                self._json(ths_auction_summary())
            elif p == "/api/ths_auction/minute_kline":
                # 分钟级 K 线 + 下单点标注: ?code=000001&date=YYYY-MM-DD(信号日)&days=5
                from minute_kline import find_stock_minutes
                code6 = re.sub(r"\D", "", q.get("code", [""])[0])[:6]
                sig = q.get("date", [""])[0]
                ndays = int(q.get("days", ["5"])[0])
                # 池归属: 依次试 csi300/500/1000 + minute_extra(散抓), 命中即用
                res = find_stock_minutes(code6, sig, ndays)
                if res:
                    self._json(res)
                else:
                    self._json({"error": f"无 {code6} 在 {sig} 前后的分钟数据 (覆盖范围见 minute_csi*)"},
                               code=404)
            elif p == "/api/jq_extra/concept_members":
                # 市场雷达热力图下钻: ?code=SCxxxx&date=YYYY-MM-DD(缺省=最新交易日)
                # src=jq → 聚宽旧成分表(存档热力图下钻), 缺省 = 同花顺成分
                self._json(concept_members_on_date(q.get("code", [""])[0],
                                                   q.get("date", [""])[0],
                                                   q.get("src", [""])[0]))
            elif p == "/api/live/kill_switch":
                set_to = q.get("set", [None])[0]
                self._json(kill_switch(set_to))
            elif p == "/api/predict_sync_status":
                with _UPDATE_LOCK:
                    pass
                self._json({"running": _PRED_SYNC["running"], "error": _PRED_SYNC["error"],
                            "finished_at": _PRED_SYNC["finished_at"]})
            else:
                self.send_error(404)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._json({"error": str(e)}, 500)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def _prewarm_parquets():
    """启动后后台预热：只预热 base 列（dt/代码/future_return/行业类型，~30MB），
    让 /api/dates、/api/cross、/api/model_picks 等常用端点秒级就绪（网络盘上 ~0.5s/index）。

    不预热全列：全列 721MB 要 14~185s/index，会霸占网络盘 I/O 反而把常用端点卡住。
    /api/shap 首次请求时再懒加载（约 14s 一次，之后命中缓存）。
    失败只打日志，不影响 server 主循环。"""
    import time
    for idx in INDICES:
        t0 = time.time()
        try:
            path = _parquet_path(idx)
            if os.path.exists(path):
                get_parquet(idx, columns=list(_BASE_COLS))
                print(f"[预热] {idx} base 列已加载 ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[预热] {idx} base 失败: {e}", flush=True)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"alpha 因子可视化服务启动: http://localhost:{port}")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  更新流水线 python: {_PY}")
    # 后台预热 parquet（不阻塞主循环；首个请求若未热则仍会触发加载，但通常预热先完成）
    threading.Thread(target=_prewarm_parquets, daemon=True).start()
    # 多线程 + 大 backlog: 浏览器会并发加载几十个 ES 模块 / 并发请求多个 API。
    # 单线程 HTTPServer 下任一慢请求(加载几 GB 行情、gzip 13MB ic_cache)会卡住其它连接;
    # 且默认 request_queue_size=5 太小, 并发一多内核直接 Connection refused → 模块加载失败 → 页面空白。
    class _Server(ThreadingHTTPServer):
        request_queue_size = 128      # 标准库默认仅 5; 提到与 macOS somaxconn 一致
        daemon_threads = True         # 主进程退出时不被残留请求线程卡住
    _Server(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
