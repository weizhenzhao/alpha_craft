#!/usr/bin/env python3
"""规则法 vs HMM 并排对比图。"""
import os, sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid", rc={"axes.unicode_minus": False})
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGIME_COLOR = {"bull": "#ffcccc", "sideways": "#eeeeee", "bear": "#cce8cc"}
LINE_COLOR = {"bull": "#e74c3c", "sideways": "#2c3e50", "bear": "#27ae60"}
REGIME_LABEL = {"bull": "Bull", "sideways": "Sideways", "bear": "Bear"}

def load(csv):
    df = pd.read_csv(os.path.join(BASE, "factor_cache", csv))
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values("dt").dropna(subset=["regime","close"]).reset_index(drop=True)
    return df[(df["dt"] >= "2025-01-01") & (df["dt"] <= "2026-12-31")].reset_index(drop=True)

def plot(ax, df, title):
    df["grp"] = (df["regime"] != df["regime"].shift()).cumsum()
    for _, g in df.groupby("grp"):
        reg = g["regime"].iloc[0]
        if reg != "sideways": continue
        ax.axvspan(g["dt"].iloc[0], g["dt"].iloc[-1], color=REGIME_COLOR[reg], alpha=0.6, lw=0, zorder=0)
    gl = list(df.groupby("grp"))
    for i, (_, g) in enumerate(gl):
        reg = g["regime"].iloc[0]
        if i > 0:
            g = pd.concat([pd.DataFrame([gl[i-1][1].iloc[-1]]), g], ignore_index=True)
        ax.plot(g["dt"], g["close"], color=LINE_COLOR[reg], lw=1.4, zorder=3)
    vc = df["regime"].value_counts()
    ax.set_title(f"{title}\nbull={vc.get('bull',0)} bear={vc.get('bear',0)} side={vc.get('sideways',0)}", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)

fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True, sharey=True)
plot(axes[0], load("market_regime_daily.csv"), "Rule-based (current: ret_w=20, bull_ret=5.0, crisis=0.85)")
plot(axes[1], load("market_regime_hmm.csv"), "HMM (3-state, forward filter)")
handles = [Patch(facecolor=REGIME_COLOR[k], edgecolor=LINE_COLOR[k], label=REGIME_LABEL[k]) for k in ["bull","sideways","bear"]]
fig.legend(handles=handles, title="Regime", loc="upper right", framealpha=0.9)
fig.suptitle("Rule-based vs HMM Regime Detection (2025–2026)", fontsize=15, fontweight="bold")
plt.tight_layout()
out = os.path.join(BASE, "data", "regime_rule_vs_hmm.png")
plt.savefig(out, dpi=130)
print(f"已保存: {out}")
