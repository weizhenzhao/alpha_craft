#!/usr/bin/env python3
"""对比新增 alpha210 前后滚动模型的每日全截面 RankIC。

用法:
    python3 scripts/compare_rolling_ic_newfactors.py

逻辑:
    对每个缓存目录(factor_values.parquet + rolling_weights.json)，
    逐日用 cohort_date <= 当日的最近 cohort 的线性权重预测截面收益，
    与 future_return 计算 Spearman RankIC，然后对比新旧缓存。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent

POOLS = [
    ("csi300", ROOT / "factor_cache_csi300", ROOT / "factor_cache_csi300_bak_20260821_pre_newfactors"),
    ("csi500", ROOT / "factor_cache_csi500", ROOT / "factor_cache_csi500_bak_20260821_pre_newfactors"),
    ("csi1000", ROOT / "factor_cache_csi1000", ROOT / "factor_cache_csi1000_bak_20260821_pre_newfactors"),
]

START = "2025-01-01"


def load_cohorts(path: Path):
    if not path.exists():
        return None
    rw = json.load(open(path))
    cohorts = rw if isinstance(rw, list) else rw.get("cohorts", [])
    rows = []
    for c in cohorts:
        rows.append(
            {
                "cohort_date": pd.to_datetime(c["cohort_date"]),
                "cols": c["model_feature_columns"],
                "intercept": c.get("intercept", 0.0),
                "coef": np.asarray(c["coef"], dtype=float),
            }
        )
    df = pd.DataFrame(rows).sort_values("cohort_date").reset_index(drop=True)
    return df


def daily_ic(fv_path: Path, cohorts: pd.DataFrame, start: str):
    fv = pd.read_parquet(fv_path, columns=None)
    dt_col = "dt"
    fv[dt_col] = pd.to_datetime(fv[dt_col])
    fv = fv[fv[dt_col] >= start]
    fv = fv.dropna(subset=["future_return"])

    dates = np.sort(fv[dt_col].unique())
    out = []
    for d in dates:
        sub_c = cohorts[cohorts["cohort_date"] <= d]
        if sub_c.empty:
            continue
        c = sub_c.iloc[-1]
        day = fv[fv[dt_col] == d]
        cols = [x for x in c["cols"] if x in day.columns]
        if len(cols) != len(c["cols"]):
            continue
        X = day[cols].to_numpy(dtype=float)
        # 与生产一致: 每日横截面 z-score 标准化 (global_scale_columns 为空时全部按日标准化)
        mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Xz = (X - mu) / sd
        pred = Xz @ c["coef"] + c["intercept"]
        mask = np.isfinite(pred)
        if mask.sum() < 30:
            continue
        ic = spearmanr(pred[mask], day["future_return"].to_numpy(dtype=float)[mask])[0]
        if np.isfinite(ic):
            out.append({"dt": d, "ic": ic})
    return pd.DataFrame(out).set_index("dt")["ic"] if out else None


def summarize(name: str, ics):
    if ics is None or len(ics) == 0:
        print(f"{name:44s} 无数据")
        return None
    print(
        f"{name:44s} days={len(ics):3d} IC={ics.mean():+.4f} "
        f"ICIR={ics.mean()/ics.std():+.3f} pos={(ics > 0).mean():.1%}"
    )
    return ics


def main():
    for pool, new_dir, old_dir in POOLS:
        print(f"\n===== {pool.upper()} =====")
        new_fv = new_dir / "factor_values.parquet"
        new_rw = load_cohorts(new_dir / "rolling_weights.json")
        old_rw = load_cohorts(old_dir / "rolling_weights.json")

        ic_new = summarize(f"{pool} NEW(+alpha210)", daily_ic(new_fv, new_rw, START) if new_rw is not None else None)
        if old_rw is None:
            print(f"{pool} OLD: 备份无 rolling_weights.json, 跳过对比")
            continue
        old_fv = old_dir / "factor_values.parquet"
        ic_old = summarize(f"{pool} OLD(基线)", daily_ic(old_fv, old_rw, START) if old_fv.exists() else None)
        if ic_new is not None and ic_old is not None:
            common = ic_new.index.intersection(ic_old.index)
            if len(common):
                d = ic_new[common] - ic_old[common]
                print(f"  共同 {len(common)} 天: ΔIC={d.mean():+.5f}, 提升天数占比 {(d > 0).mean():.1%}")


if __name__ == "__main__":
    sys.exit(main())