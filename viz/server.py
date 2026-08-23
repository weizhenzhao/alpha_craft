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
- GET /api/update_data?index=csi300  -> 后台触发该 universe 7 步更新流水线
- GET /api/update_status            -> 查询更新流水线进度
"""
import json
import os
import sys
import gzip
import subprocess
import threading
import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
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

# 125 alpha191 + alpha205，与 tools/steps.py / daily_pipeline.sh 保持一致
ALPHA_LIST = (
    "alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,"
    "alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,"
    "alpha042,alpha166,alpha142,alpha120,alpha037,alpha054,alpha061,alpha185,alpha098,"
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


def get_parquet(index):
    """按 mtime 自动重载：factor_cache_update 每次重写整个 parquet，mtime 变即重载，
    并顺带清掉 _DATES_CACHE，保证 /api/dates 等端点不会返回旧数据。"""
    path = _parquet_path(index)
    mtime = os.path.getmtime(path)
    cur = _PARQUETS.get(index)
    if cur is None or cur["mtime"] != mtime:
        cur = {"df": pd.read_parquet(path), "mtime": mtime}
        _PARQUETS[index] = cur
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


def get_summary():
    global _SUMMARY
    if _SUMMARY is None:
        _SUMMARY = json.load(open(os.path.join(DATA_DIR, "summary.json")))
    return _SUMMARY


def col_for_name(name):
    for m in get_factors():
        if m["name"] == name:
            return m["col"]
    return None


def api_cross(index, date, factor_name):
    """持仓日语义：选中日期 H = 持仓日。
    因子值取自信号日 H-1（前一交易日收盘后生成），收益 = future_return(H-1) = H 当天持仓收益。
    这样末日(最后一个有 future_return 的信号日的次日)也有收益，且与「模型选股」模块日期含义一致。"""
    df = get_parquet(index)
    col = col_for_name(factor_name)
    if col is None:
        return {"error": "unknown factor"}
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


def api_dates(index):
    """持仓日列表：每个交易日(dt[i], i>=1)作为持仓日，信号日=dt[i-1]。
    末尾追加一个合成末日(最后一信号日的次日)，用于查看最新因子与当日预测持仓。"""
    if index in _DATES_CACHE:
        return _DATES_CACHE[index]
    df = get_parquet(index)  # 若 parquet 被重写过，此处会自动重载并清掉本缓存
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
    col_map = {f["col"]: f for f in get_factors()}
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
    col2name = {f["col"]: f["name"] for f in get_factors()}
    factors = sorted(col2name.get(c, c) for c in cols)
    return {"index": index, "hold_date": hold_date, "train_date": cohort["cohort_date"],
            "n_total": len(get_factors()), "n_healthy": len(factors), "factors": factors}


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
    df = get_parquet(index)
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
def get_stock_kline(index, code, days):
    """读取行情 CSV，返回单只股票近 N 个交易日的 K 线 + 成交量 + MACD(DIF/DEA/柱)。
    行情路径与 factor_predict 一致：data/{u}_jq/{u}_jq_stock_daily.csv。
    MACD 用 pandas ewm(adjust=False) 计算，与同花顺/通达信一致。"""
    path = os.path.join(ROOT, "data", f"{index}_jq", f"{index}_jq_stock_daily.csv")
    if not os.path.exists(path):
        return {"error": "no quote csv", "path": path}
    if index not in _KLINE_CACHE:
        cols = ["代码", "简称", "dt", "开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)", "成交量(万股)"]
        df = pd.read_csv(path, usecols=cols, encoding="utf-8-sig")
        df["dt"] = pd.to_datetime(df["dt"].astype(str).str[:10])
        df = df.sort_values(["代码", "dt"]).reset_index(drop=True)
        _KLINE_CACHE[index] = df
    df = _KLINE_CACHE[index]
    sub = df[df["代码"].astype(str) == str(code)].copy()
    if len(sub) == 0:
        return {"error": "stock not found", "code": code, "index": index}
    sub = sub.sort_values("dt").tail(int(days)).reset_index(drop=True)
    close = sub["收盘价(元)"].astype(float)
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
        "code": str(code), "name": name, "index": index, "days": int(days),
        "kline": kline, "macd": macd,
    }


_PRED_CACHE = {}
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
            "ret_col": ret_col, "n": len(picks), "portfolio_ret": port_ret, "picks": picks}


# ---------------------------------------------------------------------------
# 数据更新流水线（后台单例）：点击前端"更新数据"按钮触发
# 按当前 universe 跑 7 步：聚宽日频/指数/基本面/panel → alpha → cache → predict
# ---------------------------------------------------------------------------
_UPDATE_LOCK = threading.Lock()
_UPDATE_JOB = {
    "running": False, "index": None, "step": "", "step_i": 0, "n_steps": 7,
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
    """后台线程：对指定 universe 跑盘后 7 步流水线，更新到最新交易日。"""
    fg = os.path.join(ROOT, "factor_gen")
    today = datetime.date.today().strftime("%Y-%m-%d")
    dargs = ["--start", today, "--end", today]  # 等价 steps.py 的 today=True
    steps = [
        ("1/7 拉取聚宽日频行情", [_PY, "data_daily/jqdata_daily.py"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("2/7 拉取指数行情", [_PY, "data_daily/jq_index_daily.py", "--append"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("3/7 拉取基本面", [_PY, "data_daily/jq_stock_fundamentals.py"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("4/7 合并 panel", [_PY, "data_daily/jq_stock_daily.py", "--source", "jq-daily", "--append"] + dargs + ["--universe", index], ROOT, _jq_env()),
        ("5/7 增量计算 alpha191", [_PY, "run_alphas191_incremental.py", "--workers", "4", "--alpha", ALPHA_LIST, "--universe", index], fg, _jq_env()),
        ("6/7 更新因子缓存", [_PY, "factor_cache_update.py", "--dates", "latest", "--workers", "4", "--universe", index], fg, _jq_env()),
        ("7/7 收益预测", [_PY, "factor_predict.py", "--top", "5", "--start-date", "2025-01-01", "--end-date", "2026-12-31", "--vol-lambda", "0", "--future-days", "1", "--universe", index, "--out", f"data/predict/predict_{index}_linear.csv"], fg, _jq_env()),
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
    _PARQUETS.pop(index, None)   # parquet 已被重写，强制下次重载（mtime 检测也会兜底）
    _DATES_CACHE.pop(index, None)
    _SUMMARY = None
    with _UPDATE_LOCK:
        _UPDATE_JOB.update({
            "running": False, "done": True, "error": None, "step": "完成",
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        })
    _pipeline_log(f"更新完成 {index}")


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
            else:
                self.send_error(404)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._json({"error": str(e)}, 500)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"alpha 因子可视化服务启动: http://localhost:{port}")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  更新流水线 python: {_PY}")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
