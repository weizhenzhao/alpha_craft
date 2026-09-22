#!/usr/bin/env python3
"""predict 一致性检查：CSV 是否落后于因子缓存（可自动修复）。

问题背景：流水线是 拉数→因子→缓存→预测 的接力。任何一次中断后只补跑
前几步，predict CSV 就比原料旧——末日「第二天真实收益率」全空，
viz「模型选股」显示不出收益。本脚本把「成品比原料新」变成显式断言。

用法:
  python3 scripts/predict_sync_check.py                 # 只检查，打印结果
  python3 scripts/predict_sync_check.py --fix           # 落后时自动重算
  python3 scripts/predict_sync_check.py --universe csi300 --fix
退出码: 0=一致（或已修复） 1=落后（未 --fix） 2=数据缺失
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RET_COL = "第二天真实收益率"


def check(universe: str) -> tuple[str, dict]:
    """返回 (状态, 详情)。状态: ok / stale / missing"""
    csv_path = ROOT / "data" / "predict" / f"predict_{universe}_linear.csv"
    cache_path = ROOT / f"factor_cache_{universe}" / "factor_values.parquet"
    if not csv_path.exists() or not cache_path.exists():
        return "missing", {"csv": str(csv_path), "cache": str(cache_path)}

    df = pd.read_csv(csv_path, usecols=["dt", RET_COL], encoding="utf-8-sig")
    df["dt"] = pd.to_datetime(df["dt"].astype(str).str[:10])
    last_sig = df["dt"].max()
    last = df[df["dt"] == last_sig]
    info = {"csv_last_signal": str(last_sig.date()),
            "csv_last_ret_n": int(last[RET_COL].notna().sum()),
            "csv_last_ret_total": int(len(last))}

    fr = pd.read_parquet(cache_path, columns=["dt", "future_return"])
    fr["dt"] = pd.to_datetime(fr["dt"].astype(str).str[:10])
    info["cache_last_dt"] = str(fr["dt"].max().date())
    hit = fr[fr["dt"] == last_sig]["future_return"]
    info["cache_has_ret_for_last_sig"] = bool(hit.notna().any())

    if last[RET_COL].notna().any():
        return "ok", info                    # CSV 末日收益已有 → 新鲜
    if info["cache_has_ret_for_last_sig"]:
        return "stale", info                 # 缓存有、CSV 没有 → 落后
    return "ok", info                        # 缓存也没有 → 正常时序（末日还没行情）


def fix(universe: str) -> int:
    fg = ROOT / "factor_gen"
    out = f"data/predict/predict_{universe}_linear.csv"
    cmd = [sys.executable, "factor_predict.py", "--top", "5",
           "--start-date", "2025-01-01", "--end-date", "2026-12-31",
           "--vol-lambda", "0", "--future-days", "1",
           "--universe", universe, "--out", out]
    print(f"[fix] {' '.join(cmd)}")
    env = os.environ.copy()
    py_dir = str(ROOT / "factor_gen")
    env.setdefault("PYTHONPATH", py_dir)
    return subprocess.run(cmd, cwd=fg, env=env).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="predict CSV 与因子缓存一致性检查")
    ap.add_argument("--universe", default=os.environ.get("ALPHA_UNIVERSE", "csi300"))
    ap.add_argument("--fix", action="store_true", help="落后时自动重算 predict")
    args = ap.parse_args()

    status, info = check(args.universe)
    for k, v in info.items():
        print(f"  {k}: {v}")

    if status == "missing":
        print(f"[predict_sync] 数据缺失（CSV 或缓存不存在），跳过")
        return 2
    if status == "ok":
        print(f"[predict_sync] ✅ predict 与缓存一致（{args.universe}）")
        return 0
    print(f"[predict_sync] ⚠️ predict CSV 落后于因子缓存（{args.universe}）")
    if not args.fix:
        print("      修复: python3 scripts/predict_sync_check.py --fix")
        return 1
    rc = fix(args.universe)
    if rc != 0:
        print(f"[predict_sync] 重算失败 exit={rc}")
        return 2
    status2, info2 = check(args.universe)
    print(f"[predict_sync] 重算后状态: {status2}")
    return 0 if status2 == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
