#!/usr/bin/env python3
"""校验滚动训练入选因子的 IC 方向一致性。

背景：rolling_train.py 筛选只用 |60日RankIC均值|>0.02 + 生命周期(也按绝对值)，
从不校验 IC 符号是否稳定。本脚本对指定 cohort 的每个入选因子计算：
  - 筛选窗口(60日)内 IC>0 的天数占比 pos_rate
  - pos_rate 在 [0.4, 0.6] = 方向不稳（均值靠少数大 day 撑起，符号天天换）
  - 均值方向 vs 筛选IC方向 反向 = 危险（应立即剔除）

用法:
  python3 scripts/check_ic_direction.py --universe csi300                # 最新 cohort
  python3 scripts/check_ic_direction.py --universe csi300 --cohort 2026-09-18
  python3 scripts/check_ic_direction.py --universe csi300 --all          # 全部 cohort 汇总
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(universe: str):
    rw = json.load(open(os.path.join(ROOT, f"factor_cache_{universe}", "rolling_weights.json"), encoding="utf-8"))
    ic = json.load(open(os.path.join(ROOT, "viz", "data", f"ic_cache_{universe}.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(ROOT, f"factor_cache_{universe}", "alpha_expressions.json"), encoding="utf-8"))
    col2name = {f"alpha_{e['alpha_idx']}": e["expression"] for e in meta}
    return rw, ic, col2name


def check_cohort(cohort: dict, ic: dict, col2name: dict, win: int = 60) -> list:
    """返回 [{factor, mean_ic, pos_rate, screen_ic, stability, reverse}]。"""
    cd = cohort["cohort_date"]
    out = []
    for f in cohort["model_feature_columns"]:
        nm = col2name.get(f, f)
        s = ic.get(nm)
        if not s:
            continue
        dates, ric = s["dates"], s["rank_ic"]
        idx = [i for i, d in enumerate(dates) if d < cd]
        if len(idx) < 30:
            continue
        vals = [ric[i] for i in idx[-win:] if ric[i] is not None]
        if len(vals) < 30:
            continue
        a = np.array(vals)
        mean = float(a.mean())
        pos = float((a > 0).mean())
        if pos >= 0.7 or pos <= 0.3:
            stab = "稳定"
        elif pos >= 0.6 or pos <= 0.4:
            stab = "一般"
        else:
            stab = "不稳"
        sic = (cohort.get("screen_ic") or {}).get(f)
        reverse = bool(sic is not None and mean != 0 and (sic > 0) != (mean > 0))
        out.append({"factor": nm, "mean_ic": round(mean, 4), "pos_rate": round(pos, 3),
                    "screen_ic": sic, "stability": stab, "reverse": reverse})
    out.sort(key=lambda r: abs(r["pos_rate"] - 0.5))  # 最不稳的排前面
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="csi300")
    ap.add_argument("--cohort", default=None, help="cohort 日期，默认最新")
    ap.add_argument("--all", action="store_true", help="全部 cohort 汇总统计")
    args = ap.parse_args()

    rw, ic, col2name = load(args.universe)
    cohorts = sorted(rw["cohorts"], key=lambda c: c["cohort_date"])

    if args.all:
        # 全历史：每期不稳因子占比
        print(f"{'cohort':<12}{'入选':>4}{'不稳':>5}{'反向':>5}{'不稳占比':>8}")
        n_unstable_all = n_all = 0
        for c in cohorts:
            rows = check_cohort(c, ic, col2name)
            n_un = sum(1 for r in rows if r["stability"] == "不稳")
            n_rv = sum(1 for r in rows if r["reverse"])
            n_all += len(rows)
            n_unstable_all += n_un
            print(f"{c['cohort_date']:<12}{len(rows):>4}{n_un:>5}{n_rv:>5}{(n_un / max(len(rows), 1) * 100):>7.0f}%")
        print(f"\n全历史 {len(cohorts)} 期：不稳因子合计 {n_unstable_all}/{n_all}"
              f"（{n_unstable_all / max(n_all, 1) * 100:.0f}%）")
        return

    cohort = None
    if args.cohort:
        cohort = next((c for c in cohorts if c["cohort_date"] == args.cohort), None)
        if cohort is None:
            print(f"找不到 cohort {args.cohort}；可用: {[c['cohort_date'] for c in cohorts][-5:]}")
            sys.exit(1)
    else:
        cohort = cohorts[-1]

    rows = check_cohort(cohort, ic, col2name)
    print(f"=== cohort {cohort['cohort_date']} 入选 {len(rows)} 因子的 IC 方向一致性（前60日RankIC）===")
    print(f"{'因子':<14}{'IC均值':>8}{'IC>0占比':>9}{'筛选IC':>9}  稳定度")
    for r in rows:
        flag = "  ⚠ 反向!" if r["reverse"] else ""
        print(f"{r['factor']:<14}{r['mean_ic']:>8}{r['pos_rate']:>9}{str(r['screen_ic']):>9}  {r['stability']}{flag}")
    n_un = sum(1 for r in rows if r["stability"] == "不稳")
    n_rv = sum(1 for r in rows if r["reverse"])
    print(f"\n小结：不稳 {n_un}/{len(rows)}，反向 {n_rv}/{len(rows)}")


if __name__ == "__main__":
    main()
