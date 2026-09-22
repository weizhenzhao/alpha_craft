#!/usr/bin/env python3
"""
CSI300 mono30 因子画像：风格暴露 + IC 层级聚类 + 冗余分析。

输入: factor_cache_csi300_mono30/（30 alpha + 10 辅助列, future_return）
输出: data/factor_portrait_csi300.csv + docs/factor_portrait_csi300.md

方法:
1. 每日截面 rank → 日频 Spearman IC（alpha vs future_return），按月平均得月度 IC 序列
2. 月度截面 rank 相关系数: alpha×style（风格暴露, 跨月 t 检验）、alpha×alpha（冗余度）
3. 月度 IC 序列相关矩阵 → 层级聚类（distance=1-corr, average linkage）
   - 主聚类: 合并阈值 corr≥0.7（独立信息源口径）
   - 细分聚类: corr≥0.5
4. 风格克隆检测: |风格暴露|≥0.5 的因子标记"名不副实"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ALPHA_RE = re.compile(r"^alpha\d{3}$")


def load_cache(cache_dir: str) -> tuple[pd.DataFrame, list[str], list[str], list[str], dict[int, str]]:
    parquet = Path(cache_dir) / "factor_values.parquet"
    expr_file = Path(cache_dir) / "alpha_expressions.json"
    df = pd.read_parquet(parquet)
    exprs = json.load(open(expr_file))
    idx2name = {e["alpha_idx"]: e["expression"] for e in exprs}

    alpha_cols, aux_cols, aux_names = [], [], []
    for i in sorted(idx2name):
        col = f"alpha_{i}"
        if col not in df.columns:
            continue
        name = idx2name[i]
        if ALPHA_RE.match(name):
            alpha_cols.append(col)
        else:
            aux_cols.append(col)
            aux_names.append(name)
    print(f"缓存: {parquet} | {len(df)} 行 | alpha {len(alpha_cols)} 个, 辅助 {len(aux_cols)} 个")
    print(f"alpha 映射: {[idx2name[int(c.split('_')[1])] for c in alpha_cols]}")
    print(f"辅助映射: {aux_names}")
    df = df.dropna(subset=["代码"]).copy()
    df["dt"] = pd.to_datetime(df["dt"])
    return df, alpha_cols, aux_cols, aux_names, idx2name


def daily_rank_z(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每日截面 pct-rank，再 zscore。"""
    r = df[cols].groupby(df["dt"]).rank(pct=True)
    g = r.groupby(df["dt"])
    mu = g.transform("mean")
    sd = g.transform("std").replace(0, np.nan)
    z = ((r - mu) / sd).astype("float32")
    return r, z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="factor_cache_csi300_mono30")
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--out-csv", default="data/factor_portrait_csi300.csv")
    ap.add_argument("--out-md", default="docs/factor_portrait_csi300.md")
    ap.add_argument("--clone-thr", type=float, default=0.5)
    ap.add_argument("--redund-thr", type=float, default=0.7)
    args = ap.parse_args()

    df, alpha_cols, aux_cols, aux_names, idx2name = load_cache(args.cache_dir)
    idx2label = {f"alpha_{i}": n for i, n in idx2name.items() if f"alpha_{i}" in alpha_cols}

    df = df[df["dt"] >= args.start].reset_index(drop=True)
    months = df["dt"].dt.to_period("M")
    n_months = months.nunique()
    print(f"样本: {df['dt'].min().date()} ~ {df['dt'].max().date()} | {n_months} 个月")

    cols_all = alpha_cols + aux_cols + ["future_return"]
    r, z = daily_rank_z(df, cols_all)

    # ---- 1) 日频 IC → 月度 IC ----
    zfut = z["future_return"]
    ic_daily = z[alpha_cols].mul(zfut, axis=0).groupby(df["dt"]).mean()
    # pandas 3.0: 需用 PeriodIndex 显式对齐 dt 索引, 直接传 months Series 会错位
    ic_monthly = ic_daily.groupby(pd.PeriodIndex(ic_daily.index, freq="M")).mean()

    def stats(s: pd.Series) -> tuple[float, float, float]:
        s = s.dropna()
        if len(s) < 3 or s.std() == 0:
            return (np.nan, np.nan, np.nan)
        return (s.mean(), s.mean() / s.std(), s.mean() / s.std() * np.sqrt(len(s)))

    # ---- 2) 月度截面 corr 矩阵（per-date rank 的 pearson）----
    mcols = alpha_cols + aux_cols
    mats: dict[pd.Period, pd.DataFrame] = {}
    for m, sub in r.groupby(pd.PeriodIndex(df["dt"], freq="M")):
        mats[m] = sub[mcols].corr()

    style_stack = np.stack([m.loc[alpha_cols, aux_cols].values for m in mats.values()])
    style_mean = pd.DataFrame(style_stack.mean(axis=0), index=alpha_cols, columns=aux_cols)
    style_se = pd.DataFrame(style_stack.std(axis=0, ddof=1) / np.sqrt(len(mats)), index=alpha_cols, columns=aux_cols)
    style_t = style_mean / style_se

    pair_stack = np.stack([m.loc[alpha_cols, alpha_cols].values for m in mats.values()])
    pair_avg = pd.DataFrame(pair_stack.mean(axis=0), index=alpha_cols, columns=alpha_cols)

    # ---- 3) 月度 IC 序列聚类 ----
    corr_ic = ic_monthly[alpha_cols].corr()
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    # 常数因子（IC 序列 std=0）会产生 NaN 相关: 以 0 相关处理，聚类时视为独立
    D = (1.0 - corr_ic.clip(-1, 1)).values.copy()
    np.fill_diagonal(D, 0.0)
    D = np.nan_to_num(D, nan=1.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    lab70 = fcluster(Z, t=1 - 0.7, criterion="distance")
    lab50 = fcluster(Z, t=1 - 0.5, criterion="distance")
    n_src70, n_src50 = len(set(lab70)), len(set(lab50))

    # ---- 4) 汇总表 ----
    cat_map = {}
    cat_file = PROJECT_ROOT / "data" / "factor_category_map.json"
    if cat_file.exists():
        try:
            cat_map = json.load(open(cat_file))
        except Exception:
            cat_map = {}

    rows = []
    for i, c in enumerate(alpha_cols):
        name = idx2label[c]
        m, ir, t = stats(ic_monthly[c])
        recent = ic_monthly[c].tail(12).mean()
        sm = style_mean.loc[c]
        sm_abs = sm.abs()
        top3 = sm_abs.sort_values(ascending=False).head(3)
        top_styles = "; ".join(f"{aux_names[aux_cols.index(j)] if j in aux_cols else j}:{sm_abs.loc[j]:.2f}(t={style_t.loc[c, j]:.1f})" for j in top3.index)
        redund = []
        for c2 in alpha_cols:
            if c2 == c:
                continue
            if abs(pair_avg.loc[c, c2]) >= args.redund_thr or abs(corr_ic.loc[c, c2]) >= args.redund_thr:
                redund.append(idx2label[c2])
        rows.append({
            "alpha": name, "category": cat_map.get(name, ""),
            "cluster70": lab70[i], "cluster50": lab50[i],
            "ic_mean": round(m, 4) if m == m else np.nan,
            "ic_ir": round(ir, 3) if ir == ir else np.nan,
            "ic_t": round(t, 2) if t == t else np.nan,
            "ic_12m": round(recent, 4) if recent == recent else np.nan,
            "max_style": sm_abs.max(),
            "max_style_name": aux_names[int(sm_abs.values.argmax())],
            "top_styles": top_styles,
            "style_clone": sm_abs.max() >= args.clone_thr,
            "n_redundant": len(redund),
            "redundant_with": ",".join(redund),
        })
    portrait = pd.DataFrame(rows).sort_values(["cluster70", "ic_ir"], ascending=[True, False])

    out_csv = PROJECT_ROOT / args.out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    portrait.to_csv(out_csv, index=False)

    # ---- 5) Markdown 报告 ----
    clones = portrait[portrait["style_clone"]]
    rep_lines = []
    for cl, grp in portrait.groupby("cluster70"):
        rep = grp.iloc[0]
        rep_lines.append(f"- 簇 {cl}（{len(grp)} 因子, 代表 {rep['alpha']} ICIR={rep['ic_ir']}）: {', '.join(grp['alpha'])}")
    redund_pairs = []
    seen = set()
    for i, c1 in enumerate(alpha_cols):
        for c2 in alpha_cols[i + 1:]:
            pv, iv = pair_avg.loc[c1, c2], corr_ic.loc[c1, c2]
            if abs(pv) >= args.redund_thr or abs(iv) >= args.redund_thr:
                key = tuple(sorted([idx2label[c1], idx2label[c2]]))
                if key not in seen:
                    seen.add(key)
                    redund_pairs.append((key[0], key[1], pv, iv))
    redund_pairs.sort(key=lambda x: -abs(x[2]))

    md = []
    md.append("# CSI300 mono30 因子画像\n")
    md.append(f"- 样本: {df['dt'].min().date()} ~ {df['dt'].max().date()}（{n_months} 个月, horizon=1d）")
    md.append(f"- 独立信息源: **{n_src70}** 个（IC 相关 ≥0.7 合并口径）; 细分聚类（≥0.5）: {n_src50} 个")
    md.append(f"- 风格克隆（|风格暴露|≥{args.clone_thr}）: **{len(clones)}** 个")
    md.append(f"- 冗余因子对（|corr|≥{args.redund_thr}, 因子值或 IC 任一）: {len(redund_pairs)} 对\n")
    md.append("## 各簇构成（代表 = 簇内最高 ICIR）\n")
    md.extend(rep_lines)
    md.append("\n## 风格克隆因子\n")
    if len(clones):
        for _, row in clones.iterrows():
            md.append(f"- **{row['alpha']}**: 主要暴露 {row['max_style_name']} ({row['max_style']:.2f}) | {row['top_styles']} | ICIR={row['ic_ir']}")
    else:
        md.append("- 无")
    md.append("\n## 冗余因子对 Top\n")
    for a, b, pv, iv in redund_pairs[:20]:
        md.append(f"- {a} ↔ {b}: 值corr={pv:.2f}, IC corr={iv:.2f}")
    md.append("\n## 全量明细\n")
    md.append(portrait.to_markdown(index=False))
    out_md = PROJECT_ROOT / args.out_md
    out_md.write_text("\n".join(md), encoding="utf-8")

    print(f"\n独立信息源(≥0.7): {n_src70} | 细分(≥0.5): {n_src50} | 风格克隆: {len(clones)} | 冗余对: {len(redund_pairs)}")
    print(f"输出: {out_csv} , {out_md}")


if __name__ == "__main__":
    main()