#!/usr/bin/env python3
"""按概念板块自适应标定 VOTE2 三票阈值 —— 同花顺(THS)数据源版本。

与 SC 码版 calibrate_concept_gate.py 同一套网格搜索/评分/防过拟合逻辑,
仅数据源换成 THS 版 parquet:

输入: data/ths_concept/concept_vote2_daily_ths.parquet
     (scripts/build_concept_vote2_ths.py 产出; z 序列与阈值无关, 无需重算行情)
输出: data/ths_concept/concept_gate_thresholds_ths.csv
     (concept_code, name, thr_turn, thr_amt, thr_price, source, ... sharpe 列)
     供 build_concept_vote2_ths.py 按概念套用, 重跑后 parquet 的 g_*/vote 即为调参后门控。

方法 (同 SC 版):
  - 网格: thrA/thrB ∈ {0.15,0.30,0.45,0.60,0.90}, thrC ∈ {0.20,0.35,0.50,0.70,1.00}
    (默认组合 0.30/0.30/0.50 在网格内, 若它最优自然保留)
  - 评分: strat = g·r, Sharpe = mean/std·√244; 约束: 打开占比 ∈[20%,80%],
    训练窗内开合次数 ≥8
  - 防过拟合: 训练窗 (2025-01 ~ 2026-06) 选参, 验证窗 (2026-07 ~) 只报告
  - 兜底: 训练样本 <180 天或无组合过约束 → 保持默认阈值
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THS = ROOT / "data" / "ths_concept"
SRC = THS / "concept_vote2_daily_ths.parquet"
OUT = THS / "concept_gate_thresholds_ths.csv"

TRAIN_END = "2026-06-30"   # 训练/验证切分
MIN_TRAIN_DAYS = 180       # 有效样本不足则不调参
MIN_COV, MAX_COV = 0.20, 0.80
MIN_FLIPS = 8
ANN = np.sqrt(244)
DEFAULT = (0.30, 0.30, 0.50)
GRID_AB = [0.15, 0.30, 0.45, 0.60, 0.90]
GRID_C = [0.20, 0.35, 0.50, 0.70, 1.00]


def hyst_vec(z: np.ndarray, thr: float) -> np.ndarray:
    """迟滞门: 上穿 +thr 开、下破 -thr 关, NaN 保持原状态, 初始关。
    与 build_concept_vote2_ths.hyst 语义一致, 用 ffill 向量化实现。"""
    s = np.where(z > thr, 1.0, np.where(z < -thr, 0.0, np.nan))
    return pd.Series(s).ffill().fillna(0.0).to_numpy()


def gate_vote(zA, zB, zC, tA, tB, tC) -> np.ndarray:
    v = hyst_vec(zA, tA) + hyst_vec(zB, tB) + hyst_vec(zC, tC)
    return (v >= 2).astype(np.int8)


def sharpe(g: np.ndarray, r: np.ndarray) -> float:
    strat = g * r
    sd = strat.std()
    if sd <= 1e-12:
        return -9.9
    return float(strat.mean() / sd * ANN)


def evaluate(zA, zB, zC, r, m_tr, m_va, tA, tB, tC):
    """返回 (train sharpe, train cov, train flips, val sharpe)。"""
    g = gate_vote(zA, zB, zC, tA, tB, tC)
    gtr, rtr = g[m_tr], r[m_tr]
    cov = float(gtr.mean())
    flips = int(np.sum(gtr[1:] != gtr[:-1]))
    s_tr = sharpe(gtr, rtr)
    s_va = sharpe(g[m_va], r[m_va])
    return s_tr, cov, flips, s_va


def main() -> None:
    t0 = time.time()
    o = pd.read_parquet(SRC)
    o["date"] = pd.to_datetime(o["date"])
    o = o.sort_values(["concept_code", "date"])

    cut = pd.Timestamp(TRAIN_END)
    rows = []
    n_default = n_tuned = n_skip = 0
    for code, g in o.groupby("concept_code", sort=True):
        if g["is_basket"].iloc[0] == 1 or g["is_stale"].iloc[0] == 1:
            continue
        d = g["date"]
        win = d >= pd.Timestamp("2025-01-01")
        price = g["price_idx"].astype(float)
        r_full = price.pct_change()                  # 门控策略的标的日收益
        valid = win & r_full.notna()
        n_tr = int((valid & (d <= cut)).sum())
        if n_tr < MIN_TRAIN_DAYS:
            n_skip += 1
            continue
        zA = g["z_turn"].to_numpy(dtype=float)
        zB = g["z_amt"].to_numpy(dtype=float)
        zC = g["z_price"].to_numpy(dtype=float)
        r = r_full.to_numpy()
        m_tr = (win & (d <= cut) & r_full.notna()).to_numpy()
        m_va = (win & (d > cut) & r_full.notna()).to_numpy()

        # 网格搜索: 训练窗 Sharpe 最大且过约束
        best = None
        for tA in GRID_AB:
            for tB in GRID_AB:
                for tC in GRID_C:
                    if (tA, tB, tC) == DEFAULT:
                        base_tr, base_cov, base_fl, base_va = evaluate(
                            zA, zB, zC, r, m_tr, m_va, tA, tB, tC)
                    s_tr, cov, fl, s_va = evaluate(zA, zB, zC, r, m_tr, m_va, tA, tB, tC)
                    if not (MIN_COV <= cov <= MAX_COV and fl >= MIN_FLIPS):
                        continue
                    if best is None or s_tr > best[0]:
                        best = (s_tr, cov, fl, s_va, tA, tB, tC)
        if best is None or best[0] <= base_tr:
            tA, tB, tC = DEFAULT
            s_tr, cov, fl, s_va = base_tr, base_cov, base_fl, base_va
            n_default += 1
            src = "默认"
        else:
            s_tr, cov, fl, s_va, tA, tB, tC = best
            n_tuned += 1
            src = "调参"
        rows.append({
            "concept_code": code, "name": g["name"].iloc[0],
            "thr_turn": tA, "thr_amt": tB, "thr_price": tC, "source": src,
            "sharpe_tr_default": round(base_tr, 3), "sharpe_va_default": round(base_va, 3),
            "sharpe_tr_tuned": round(s_tr, 3), "sharpe_va_tuned": round(s_va, 3),
            "cov_tr_default": round(float(base_cov), 3), "cov_tr_tuned": round(cov, 3),
            "flips_tr": fl,
        })

    df = pd.DataFrame(rows).sort_values("sharpe_tr_tuned", ascending=False)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"标定完成: {len(df)} 概念  默认 {n_default} / 调参 {n_tuned} / 跳过 {n_skip}")
    print(f"训练窗 Sharpe 中位数: 默认 {df['sharpe_tr_default'].median():.3f}"
          f" → 调参 {df['sharpe_tr_tuned'].median():.3f}")
    print(f"验证窗 Sharpe 为正比例: "
          f"{(df['sharpe_va_tuned'] > 0).mean() * 100:.0f}% (调参) / "
          f"{(df['sharpe_va_default'] > 0).mean() * 100:.0f}% (默认)")
    print(f"写入 {OUT}  用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
