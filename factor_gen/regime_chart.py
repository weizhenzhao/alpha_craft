#!/usr/bin/env python3
"""画大盘走势 + regime 着色图（seaborn）。
支持自定义窗口参数：--ret-w --bull-ret --adx-w --bull-adx --crisis --out --start --end
不带参数时读取 factor_cache/market_regime_daily.csv（当前生效配置）。"""
import os, sys, argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("--ret-w", type=int, default=None)
ap.add_argument("--bull-ret", type=float, default=None)
ap.add_argument("--adx-w", type=int, default=14)
ap.add_argument("--bull-adx", type=float, default=20.0)
ap.add_argument("--crisis", type=float, default=0.85)
ap.add_argument("--vol-w", type=int, default=20)
ap.add_argument("--start", type=str, default="2025-01-01")
ap.add_argument("--end", type=str, default="2026-12-31")
ap.add_argument("--csv", type=str, default="market_regime_daily.csv", help="regime csv 文件名(在 factor_cache 下)")
ap.add_argument("--out", type=str, default=None)
ap.add_argument("--title", type=str, default=None)
args = ap.parse_args()

if args.ret_w is not None and args.bull_ret is not None:
    from factor_gen.regime_grid_search import build_regime_grid
    index_csv = os.path.join(BASE, "data", "csi800_jq_index_daily.csv")
    df = build_regime_grid(index_csv, args.adx_w, args.ret_w, args.vol_w,
                          args.bull_adx, args.bull_ret, args.crisis)
    df["dt"] = pd.to_datetime(df["dt"])
    cfg_tag = f"ret_w={args.ret_w},bull_ret={args.bull_ret},adx_w={args.adx_w}"
else:
    df = pd.read_csv(os.path.join(BASE, "factor_cache", args.csv))
    df["dt"] = pd.to_datetime(df["dt"])
    cfg_tag = "current(ret_w=20,bull_ret=5.0,adx_w=14)"

df = df.sort_values("dt").reset_index(drop=True)
df = df.dropna(subset=["regime","close"]).reset_index(drop=True)
df = df[(df["dt"] >= args.start) & (df["dt"] <= args.end)].reset_index(drop=True)

REGIME_COLOR = {"bull": "#ffcccc", "sideways": "#eeeeee", "bear": "#cce8cc"}
REGIME_LABEL = {"bull": "Bull (up)", "sideways": "Sideways", "bear": "Bear (down)"}
LINE_COLOR = {"bull": "#e74c3c", "sideways": "#2c3e50", "bear": "#27ae60"}

fig, ax = plt.subplots(figsize=(16, 7))

df["regime_grp"] = (df["regime"] != df["regime"].shift()).cumsum()
for _, g in df.groupby("regime_grp"):
    reg = g["regime"].iloc[0]
    if reg != "sideways":
        continue
    x0, x1 = g["dt"].iloc[0], g["dt"].iloc[-1]
    ax.axvspan(x0, x1, color=REGIME_COLOR[reg], alpha=0.6, lw=0, zorder=0)

grp_list = list(df.groupby("regime_grp"))
for i, (_, g) in enumerate(grp_list):
    reg = g["regime"].iloc[0]
    if i > 0:
        prev = grp_list[i-1][1].iloc[-1]
        g = pd.concat([pd.DataFrame([prev]), g], ignore_index=True)
    ax.plot(g["dt"], g["close"], color=LINE_COLOR[reg], lw=1.6, zorder=3)

for _, g in df.groupby("regime_grp"):
    reg = g["regime"].iloc[0]
    mid = g["dt"].iloc[len(g)//2]
    y = g["close"].iloc[len(g)//2]
    ax.scatter([mid], [y], color=LINE_COLOR[reg], s=28, zorder=4, edgecolor="white", lw=0.6)

title = args.title or f"CSI800 Index & Market Regime ({args.start[:4]}–{args.end[:4]}) [{cfg_tag}]"
ax.set_title(title, fontsize=14, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Close")
ax.legend(handles=[Patch(facecolor=REGIME_COLOR[k], edgecolor=LINE_COLOR[k], label=REGIME_LABEL[k])
                   for k in ["bull","sideways","bear"]],
          title="Regime", loc="upper left", framealpha=0.9)
ax.margins(x=0.005)
plt.tight_layout()

out = args.out or os.path.join(BASE, "data", "market_regime_chart.png")
plt.savefig(out, dpi=140)
print(f"已保存: {out}")
vc = df["regime"].value_counts()
print(f"配置: {cfg_tag}")
print(f"bull={vc.get('bull',0)} bear={vc.get('bear',0)} sideways={vc.get('sideways',0)}")
