#!/usr/bin/env python3
"""
预计算 alpha 因子可视化所需数据：
1. 因子元数据 factors.json  —— 名称、主族、alpha_idx
2. 逐日横截面 IC / RankIC 时序 ic_cache_<index>.json  —— 135 因子 × 全部交易日

数据源：factor_cache_csiXXX/factor_values.parquet
  列：dt, 代码, future_return(次日收益), 行业类型, alpha_0..alpha_134
映射：factor_cache_csiXXX/alpha_expressions.json  —— alpha_idx -> expression/primary_family

并行：
  --workers N   指数串行；每个指数内部按因子列分块多线程（默认 4）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDICES = ["csi300", "csi500", "csi1000"]
INDEX_LABELS = {"csi300": "沪深300", "csi500": "中证500", "csi1000": "中证1000"}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_DEFAULT_WORKERS = 4


def _apply_thread_limit(n: int = 1) -> None:
    """限制 BLAS 线程，避免多进程 × 多线程把内存/CPU 打满。"""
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


_apply_thread_limit(1)


def load_factor_meta(index):
    """从 alpha_expressions.json 读元数据；primary_family 缺失时回退 factor_category_map.csv。"""
    cache = os.path.join(ROOT, f"factor_cache_{index}")
    exprs = json.load(open(os.path.join(cache, "alpha_expressions.json"), encoding="utf-8"))
    cat_fallback = {}
    cat_path = os.path.join(cache, "factor_category_map.csv")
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
        meta.append({
            "col": f"alpha_{e['alpha_idx']}",
            "name": name,
            "family": fam,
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


def _series_to_list(s, dates):
    vals = s.reindex(dates).values
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 5)
            for v in vals]


def _ic_chunk_worker(payload):
    """一块因子：只拿 dt / future_return / fr_rank + 本块列，算 IC + RankIC。"""
    _apply_thread_limit(1)
    dt, fr, fr_rank, meta_chunk, X, dates = payload
    # 构造最小 DataFrame，避免共享可变状态
    base = pd.DataFrame({"dt": dt, "future_return": fr, "fr_rank": fr_rank})
    out = {}
    for j, m in enumerate(meta_chunk):
        col = m["col"]
        base[col] = X[:, j]
        ic = cross_corr_per_date(base, col, "future_return")
        base["_f_rank"] = base.groupby("dt")[col].rank()
        ric = cross_corr_per_date(base, "_f_rank", "fr_rank")
        out[m["name"]] = {
            "ic": _series_to_list(ic, dates),
            "rank_ic": _series_to_list(ric, dates),
        }
        del base[col]
        if "_f_rank" in base.columns:
            del base["_f_rank"]
    return out


def build_ic_cache(index, n_workers: int = _DEFAULT_WORKERS):
    print(f"[{index}] 读取 parquet ...", flush=True)
    df = pd.read_parquet(os.path.join(ROOT, f"factor_cache_{index}", "factor_values.parquet"))
    meta = load_factor_meta(index)
    factor_cols = [m["col"] for m in meta]

    keep = ["dt", "代码", "future_return"] + factor_cols
    # 行业类型仅历史兼容，IC 不用
    df = df[[c for c in keep if c in df.columns]].copy()
    df = df.sort_values("dt").reset_index(drop=True)

    print(f"[{index}] 计算 future_return 每日 rank ...", flush=True)
    df["fr_rank"] = df.groupby("dt")["future_return"].rank()

    dates = sorted(df["dt"].unique())
    date_str = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    dt = df["dt"].to_numpy()
    fr = df["future_return"].to_numpy()
    fr_rank = df["fr_rank"].to_numpy()

    n_workers = max(1, min(int(n_workers), len(meta) or 1))
    print(f"[{index}] 计算 IC/RankIC：{len(meta)} 因子, workers={n_workers}", flush=True)

    out = {}
    if n_workers <= 1:
        for i, m in enumerate(meta):
            col = m["col"]
            ic = cross_corr_per_date(df, col, "future_return")
            df["_f_rank"] = df.groupby("dt")[col].rank()
            ric = cross_corr_per_date(df, "_f_rank", "fr_rank")
            out[m["name"]] = {
                "dates": date_str,
                "ic": _series_to_list(ic, dates),
                "rank_ic": _series_to_list(ric, dates),
            }
            if (i + 1) % 20 == 0:
                print(f"[{index}] {i+1}/{len(meta)} 因子完成", flush=True)
    else:
        chunks = _split_chunks(meta, n_workers)
        tasks = []
        for chunk in chunks:
            cols = [m["col"] for m in chunk]
            X = df[cols].to_numpy(dtype=np.float64, copy=True)
            tasks.append((dt, fr, fr_rank, chunk, X, dates))
        done = 0
        # 多线程分块：groupby rank/corr 大部分在 C 层释放 GIL，
        # 实测比 spawn 多进程快 ~2 倍，且省去每 worker 一份面板副本
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_ic_chunk_worker, tasks):
                for name, payload in part.items():
                    out[name] = {
                        "dates": date_str,
                        "ic": payload["ic"],
                        "rank_ic": payload["rank_ic"],
                    }
                done += len(part)
                print(f"[{index}] {done}/{len(meta)} 因子完成", flush=True)

    # 按 meta 顺序写出，保持稳定
    ordered = {m["name"]: out[m["name"]] for m in meta if m["name"] in out}
    path = os.path.join(DATA_DIR, f"ic_cache_{index}.json")
    json.dump(ordered, open(path, "w"))
    print(f"[{index}] 写入 {path}  ({len(ordered)} 因子 × {len(dates)} 日)", flush=True)
    return path


def build_factors_meta(indices=None):
    indices = indices or INDICES
    # 三个指数因子集通常一致，取第一个作基准
    base = indices[0] if indices else "csi300"
    meta = load_factor_meta(base)
    json.dump(meta, open(os.path.join(DATA_DIR, "factors.json"), "w"), ensure_ascii=False)
    print(f"写入 {DATA_DIR}/factors.json  ({len(meta)} 因子, 基准={base})", flush=True)

    # 合并已有 summary：--index 只构建部分指数时，保留其他指数的旧条目，避免覆盖丢失
    summary_path = os.path.join(DATA_DIR, "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        try:
            summary = json.load(open(summary_path))
        except (json.JSONDecodeError, OSError):
            summary = {}
    for index in indices:
        path = os.path.join(ROOT, f"factor_cache_{index}", "factor_values.parquet")
        if not os.path.exists(path):
            print(f"  跳过 summary[{index}]：无 {path}", flush=True)
            continue
        df = pd.read_parquet(path, columns=["dt", "future_return"])
        g = df.groupby("dt")["future_return"].apply(lambda s: s.isna().mean())
        last_full = g[g == 0.0].index.max()
        last_all = g.index.max()
        summary[index] = {
            "label": INDEX_LABELS.get(index, index),
            "last_date": pd.Timestamp(last_all).strftime("%Y-%m-%d"),
            "last_date_with_return": pd.Timestamp(last_full).strftime("%Y-%m-%d"),
            "n_dates": int(len(g)),
        }
    json.dump(summary, open(summary_path, "w"), ensure_ascii=False)
    print(f"写入 {summary_path} ({len(summary)} 指数: {sorted(summary.keys())})", flush=True)


def main():
    ap = argparse.ArgumentParser(description="预计算 viz factors.json / ic_cache_*.json")
    ap.add_argument(
        "--workers", type=int, default=_DEFAULT_WORKERS,
        help=f"每个指数内部的因子分块多线程数（默认 {_DEFAULT_WORKERS}；1=串行）。指数之间始终串行。",
    )
    ap.add_argument(
        "--index", action="append", dest="indices", default=None,
        choices=INDICES,
        help="只构建指定指数，可重复；默认 csi300/csi500/csi1000",
    )
    args = ap.parse_args()
    indices = args.indices or list(INDICES)
    n_workers = max(1, int(args.workers))

    os.makedirs(DATA_DIR, exist_ok=True)
    build_factors_meta(indices)

    for index in indices:
        build_ic_cache(index, n_workers=n_workers)
    print("完成。")


if __name__ == "__main__":
    main()
