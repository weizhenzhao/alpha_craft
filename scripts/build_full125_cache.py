#!/usr/bin/env python3
"""拼装 csi300 生产池 125 alpha 长表缓存，供 factor_portrait / 字典合成使用。

数据源:
  alphas/csi300/2026/alphaXXX.csv   宽表 (date × 股票代码)
  factor_cache_csi300_mono30/       aux 10 列 + future_return + 行业类型

输出 factor_cache_csi300_full125/:
  factor_values.parquet   长表 dt×代码×alpha_i(125)×aux(10)×future_return
  alpha_expressions.json  alpha_idx → 表达式名（与 portrait 兼容）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.steps import ALPHA_LIST  # noqa: E402

AUX_ORDER = [
    "成交量(万股)", "换手率(%)", "PE市盈率", "总市值(万元)", "净利润",
    "营业收入", "净资产", "个股动量_5d", "个股动量_20d", "指数残差b1",
]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha-dir", default="alphas/csi300/2026")
    ap.add_argument("--aux-cache", default="factor_cache_csi300_mono30")
    ap.add_argument("--out-dir", default="factor_cache_csi300_full125")
    ap.add_argument("--start", default="2017-01-01")
    args = ap.parse_args()

    alpha_list = [a.strip() for a in ALPHA_LIST.split(",") if a.strip()]
    assert len(alpha_list) == 126, f"ALPHA_LIST 应为 126 个（原125+alpha001）, 实际 {len(alpha_list)}"
    alpha_dir = PROJECT_ROOT / args.alpha_dir
    missing = [a for a in alpha_list if not (alpha_dir / f"{a}.csv").exists()]
    assert not missing, f"缺少 CSV: {missing}"

    # 基础骨架: dt × 代码（取自 mono30 缓存, 已含 future_return/aux/行业）
    # mono30 parquet 中 aux 列名是 alpha_{idx}, 名字在 alpha_expressions.json
    mono_exprs = json.load(open(PROJECT_ROOT / args.aux_cache / "alpha_expressions.json"))
    aux_idx = {e["alpha_idx"]: e["expression"] for e in mono_exprs
               if not e["expression"].startswith("alpha")}
    assert set(aux_idx.values()) == set(AUX_ORDER), f"aux 名不符: {aux_idx}"

    aux_df = pd.read_parquet(PROJECT_ROOT / args.aux_cache / "factor_values.parquet")
    aux_df = aux_df.dropna(subset=["代码"]).copy()
    aux_df["dt"] = pd.to_datetime(aux_df["dt"])
    aux_df = aux_df[aux_df["dt"] >= pd.Timestamp(args.start)].reset_index(drop=True)
    base_cols = ["dt", "代码", "future_return", "行业类型"] + [f"alpha_{k}" for k in sorted(aux_idx)]
    aux_df = aux_df[base_cols].rename(columns={f"alpha_{k}": f"alpha_{125 + j}"
                                               for j, k in enumerate(sorted(aux_idx))})
    print(f"骨架: {len(aux_df)} 行 | aux {len(aux_idx)} 列")

    # 每个 alpha 宽表 melt 后按 (dt,代码) join
    wide_frames = []
    for i, name in enumerate(alpha_list):
        f = alpha_dir / f"{name}.csv"
        w = pd.read_csv(f)
        w = w.rename(columns={"date": "dt"})
        w["dt"] = pd.to_datetime(w["dt"])
        w = w[w["dt"] >= pd.Timestamp(args.start)]
        m = w.melt(id_vars="dt", var_name="代码", value_name=f"alpha_{i}").dropna(subset=[f"alpha_{i}"])
        wide_frames.append(m.set_index(["dt", "代码"])[f"alpha_{i}"])
        if (i + 1) % 25 == 0:
            print(f"  已读 {i + 1}/125")

    big = aux_df.set_index(["dt", "代码"])
    joined = pd.concat([big] + wide_frames, axis=1, join="inner").reset_index()
    alpha_cols = [f"alpha_{i}" for i in range(len(alpha_list))]
    joined[alpha_cols] = joined[alpha_cols].astype("float32")
    print(f"合并后: {len(joined)} 行 × {joined.shape[1]} 列 | dt {joined['dt'].min().date()} ~ {joined['dt'].max().date()}")
    for i in [0, len(alpha_list) - 1]:
        c = f"alpha_{i}"
        cov = joined[c].notna().mean()
        print(f"  覆盖率 {alpha_list[i]}: {cov:.3f}")

    out = PROJECT_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(out / "factor_values.parquet", index=False)

    exprs = []
    idx_map = {}
    for i, name in enumerate(alpha_list):
        exprs.append({"alpha_idx": i, "expression": name,
                      "primary_family": "", "family": []})
        idx_map[name] = i
    for j, aux in enumerate(AUX_ORDER):
        exprs.append({"alpha_idx": 125 + j, "expression": aux,
                      "primary_family": "aux", "family": ["aux"]})
    (out / "alpha_expressions.json").write_text(
        json.dumps(exprs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"输出: {out}/factor_values.parquet , alpha_expressions.json")


if __name__ == "__main__":
    main()
