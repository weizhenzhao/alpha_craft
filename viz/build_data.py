#!/usr/bin/env python3
"""
预计算 alpha 因子可视化所需数据：
1. 因子元数据 factors.json  —— 名称、主族、alpha_idx
2. 逐日横截面 IC / RankIC 时序 ic_cache_<index>.json  —— 135 因子 × 全部交易日

数据源：factor_cache_csiXXX/factor_values.parquet
  列：dt, 代码, future_return(次日收益), 行业类型, alpha_0..alpha_134
映射：factor_cache_csiXXX/alpha_expressions.json  —— alpha_idx -> expression/primary_family
"""
import json
import os
import sys
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDICES = ["csi300", "csi500", "csi1000"]
INDEX_LABELS = {"csi300": "沪深300", "csi500": "中证500", "csi1000": "中证1000"}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_factor_meta(index):
    exprs = json.load(open(os.path.join(ROOT, f"factor_cache_{index}", "alpha_expressions.json")))
    meta = []
    for e in exprs:
        meta.append({
            "col": f"alpha_{e['alpha_idx']}",
            "name": e["expression"],
            "family": e.get("primary_family", "其他"),
            "idx": e["alpha_idx"],
        })
    return meta


def cross_corr_per_date(df, x, y, date_col="dt"):
    """向量化逐日 Pearson 相关系数。"""
    g = df.groupby(date_col)
    xmean = g[x].transform("mean")
    xstd = g[x].transform("std")
    ymean = g[y].transform("mean")
    ystd = g[y].transform("std")
    dx = (df[x] - xmean) / xstd.replace(0, np.nan)
    dy = (df[y] - ymean) / ystd.replace(0, np.nan)
    prod = dx * dy
    # 每日至少需要 5 个非空对才计算
    cnt = prod.groupby(df[date_col]).count()
    s = prod.groupby(df[date_col]).mean()
    s[cnt < 5] = np.nan
    return s


def build_ic_cache(index):
    print(f"[{index}] 读取 parquet ...", flush=True)
    df = pd.read_parquet(os.path.join(ROOT, f"factor_cache_{index}", "factor_values.parquet"))
    meta = load_factor_meta(index)
    factor_cols = [m["col"] for m in meta]

    df = df[["dt", "代码", "future_return", "行业类型"] + factor_cols].copy()
    df = df.sort_values("dt").reset_index(drop=True)

    # RankIC: 先按日对 future_return 和每个因子做 rank，再 Pearson
    print(f"[{index}] 计算 future_return 每日 rank ...", flush=True)
    df["fr_rank"] = df.groupby("dt")["future_return"].rank()

    dates = sorted(df["dt"].unique())
    date_str = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]

    out = {}
    for i, m in enumerate(meta):
        col = m["col"]
        # Pearson IC
        ic = cross_corr_per_date(df, col, "future_return")
        # RankIC: 因子值按日 rank 后与 fr_rank 相关
        df["_f_rank"] = df.groupby("dt")[col].rank()
        ric = cross_corr_per_date(df, "_f_rank", "fr_rank")
        out[m["name"]] = {
            "dates": date_str,
            "ic": [None if np.isnan(v) else round(float(v), 5) for v in ic.reindex(dates).values],
            "rank_ic": [None if np.isnan(v) else round(float(v), 5) for v in ric.reindex(dates).values],
        }
        if (i + 1) % 20 == 0:
            print(f"[{index}] {i+1}/{len(meta)} 因子完成", flush=True)

    path = os.path.join(DATA_DIR, f"ic_cache_{index}.json")
    json.dump(out, open(path, "w"))
    print(f"[{index}] 写入 {path}  ({len(meta)} 因子 × {len(dates)} 日)", flush=True)


def build_factors_meta():
    # 三个指数因子集一致，取 csi300 作基准
    meta = load_factor_meta("csi300")
    json.dump(meta, open(os.path.join(DATA_DIR, "factors.json"), "w"), ensure_ascii=False)
    print(f"写入 {DATA_DIR}/factors.json  ({len(meta)} 因子)", flush=True)

    # 各指数末日 + 末日(有次日收益)
    summary = {}
    for index in INDICES:
        df = pd.read_parquet(os.path.join(ROOT, f"factor_cache_{index}", "factor_values.parquet"), columns=["dt", "future_return"])
        g = df.groupby("dt")["future_return"].apply(lambda s: s.isna().mean())
        last_full = g[g == 0.0].index.max()
        last_all = g.index.max()
        summary[index] = {
            "label": INDEX_LABELS[index],
            "last_date": pd.Timestamp(last_all).strftime("%Y-%m-%d"),
            "last_date_with_return": pd.Timestamp(last_full).strftime("%Y-%m-%d"),
            "n_dates": int(len(g)),
        }
    json.dump(summary, open(os.path.join(DATA_DIR, "summary.json"), "w"), ensure_ascii=False)
    print(f"写入 {DATA_DIR}/summary.json", flush=True)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    build_factors_meta()
    for index in INDICES:
        build_ic_cache(index)
    print("完成。")


if __name__ == "__main__":
    main()
