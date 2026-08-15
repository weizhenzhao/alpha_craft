#!/usr/bin/env python3
"""2x2 子图对比不同窗口配置的 regime 判定。"""
import os, sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "factor_gen"))
sns.set_theme(style="whitegrid", rc={"axes.unicode_minus": False})
from factor_gen.regime_grid_search import build_regime_grid

index_csv = os.path.join(BASE, "data", "csi800_jq_index_daily.csv")

CONFIGS = [
    ("A: ret_w=20, ret=5.0 (current)", 14, 20, 20, 20.0, 5.0, 0.85),
    ("B: ret_w=20, ret=3.0",           14, 20, 20, 20.0, 3.0, 0.85),
    ("C: ret_w=15, ret=2.0",           14, 15, 20, 20.0, 2.0, 0.85),
    ("D: ret_w=10, ret=1.5",           14, 10, 20, 20.0, 1.5, 0.85),
]

REGIME_COLOR = {"bull": "#ffcccc", "sideways": "#eeeeee", "bear": "#cce8cc"}
LINE_COLOR = {"bull": "#e74c3c", "sideways": "#2c3e50", "bear": "#27ae60"}
REGIME_LABEL = {"bull": "Bull", "sideways": "Sideways", "bear": "Bear"}

fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=True, sharey=True)
axes = axes.flatten()

for ax, (label, adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis) in zip(axes, CONFIGS):
    df = build_regime_grid(index_csv, adx_w, ret_w, vol_w, bull_adx, bull_ret, crisis)
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values("dt").reset_index(drop=True).dropna(subset=["regime","close"])
    df = df[(df["dt"] >= "2025-01-01") & (df["dt"] <= "2026-12-31")].reset_index(drop=True)

    df["regime_grp"] = (df["regime"] != df["regime"].shift()).cumsum()
    for _, g in df.groupby("regime_grp"):
        reg = g["regime"].iloc[0]
        if reg != "sideways": continue
        ax.axvspan(g["dt"].iloc[0], g["dt"].iloc[-1], color=REGIME_COLOR[reg], alpha=0.6, lw=0, zorder=0)

    grp_list = list(df.groupby("regime_grp"))
    for i, (_, g) in enumerate(grp_list):
        reg = g["regime"].iloc[0]
        if i > 0:
            g = pd.concat([pd.DataFrame([grp_list[i-1][1].iloc[-1]]), g], ignore_index=True)
        ax.plot(g["dt"], g["close"], color=LINE_COLOR[reg], lw=1.4, zorder=3)

    vc = df["regime"].value_counts()
    ax.set_title(f"{label}\nbull={vc.get('bull',0)} bear={vc.get('bear',0)} side={vc.get('sideways',0)}",
                 fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)

handles = [Patch(facecolor=REGIME_COLOR[k], edgecolor=LINE_COLOR[k], label=REGIME_LABEL[k]) for k in ["bull","sideways","bear"]]
fig.legend(handles=handles, title="Regime", loc="upper right", framealpha=0.9)
fig.suptitle("Regime Detection: Window/Threshold Comparison (2025–2026)", fontsize=15, fontweight="bold")
plt.tight_layout()
out = os.path.join(BASE, "data", "market_regime_compare.png")
plt.savefig(out, dpi=130)
print(f"已保存: {out}")
