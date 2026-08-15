#!/usr/bin/env python3
"""10 分位分层回测：参考 factor_predict.py 的预测流程。
每天：① 剔除信号日 T 涨跌停/停牌 → ② predict_fn 标准化预测（横截面 z-score 基于干净宇宙）
→ ③ 按预测分数排序分 40 组（每组~20只）→ ④ 组内等权，用 future_return 算日收益
→ ⑤ 累积 cumprod，画 40 条曲线，看因子单调性。"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
sns.set_theme(style="whitegrid", rc={"axes.unicode_minus": False})

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "factor_gen"))
from factor_gen.factor_predict import (
    load_factor_values, load_scaling_params, load_linear_weights,
    load_scaling_params_per_stock, load_alpha_names, build_linear_predictor,
    load_unbuyable_stocks, FILTER_UNBUYABLE,
)
from stock_data import stock_data_path
cache_dir = os.path.join(BASE, "factor_cache")
data_csv = stock_data_path(BASE)

factor_df = load_factor_values(cache_dir)
factor_df["dt"] = pd.to_datetime(factor_df["dt"])
unique_dates = sorted(factor_df["dt"].dropna().unique())
dates_to_use = [d for d in unique_dates if pd.Timestamp("2025-01-01") <= pd.Timestamp(d) <= pd.Timestamp("2026-12-31")]
print(f"区间 2025-2026 共{len(dates_to_use)}天")

scaling_params = load_scaling_params(cache_dir)
linear_params = load_linear_weights(cache_dir)
scale_per_stock = None
if linear_params.get("scale_mode") == "per_stock":
    try: scale_per_stock = load_scaling_params_per_stock(cache_dir)
    except FileNotFoundError: pass
name_map = load_alpha_names(cache_dir)
predict_fn, _ = build_linear_predictor(scaling_params, linear_params, scale_per_stock, rolling_history_df=factor_df, name_map=name_map)

# 信号日 T 涨跌停/停牌过滤（与 factor_predict.py 主流程一致）
unbuyable_map = load_unbuyable_stocks(data_csv, dates_to_use) if FILTER_UNBUYABLE else {}
if unbuyable_map:
    n_excl = sum(len(s) for s in unbuyable_map.values())
    print(f"已加载信号日涨跌停/停牌过滤: {len(unbuyable_map)} 天共 {n_excl} 条")

N_GROUPS = 40
group_daily = {g: [] for g in range(1, N_GROUPS+1)}
dates_used = []
for d in dates_to_use:
    # ① 剔除信号日 T 涨跌停/停牌（与主流程一致）
    day_df = factor_df[factor_df["dt"] == d].copy()
    if len(day_df) == 0:
        continue
    dt_norm = pd.Timestamp(d).normalize()
    exclude_codes = unbuyable_map.get(dt_norm, set())
    if exclude_codes:
        day_df_excl = day_df[~day_df["代码"].astype(str).isin(exclude_codes)]
        if len(day_df_excl) > 0:
            day_df = day_df_excl
    if len(day_df) < N_GROUPS or "future_return" not in day_df.columns:
        continue
    # ② predict_fn 标准化预测（横截面 z-score 基于剔除后的干净宇宙，与主流程一致）
    pred = predict_fn(day_df).values
    day_df["pred"] = pred
    day_df = day_df.dropna(subset=["pred", "future_return"])
    if len(day_df) < N_GROUPS:
        continue
    # ③ 按预测分数降序排序，分 40 组（第1组=最高分）
    day_df = day_df.sort_values("pred", ascending=False).reset_index(drop=True)
    day_df["group"] = pd.qcut(day_df.index, N_GROUPS, labels=list(range(1, N_GROUPS+1)))
    # ④ 组内等权日收益
    for g in range(1, N_GROUPS+1):
        gret = day_df.loc[day_df["group"] == g, "future_return"].mean()
        group_daily[g].append(gret if pd.notna(gret) else 0.0)
    dates_used.append(d)

dates_used = pd.to_datetime(dates_used)
print(f"有效天数: {len(dates_used)}")

# ⑤ 累积收益画图
fig, ax = plt.subplots(figsize=(14, 7))
palette = sns.color_palette("RdYlGn", N_GROUPS)
for g in range(1, N_GROUPS+1):
    rets = np.array(group_daily[g])
    cum = np.cumprod(1 + rets) - 1
    label = f"Q{g} (高分)" if g == 1 else (f"Q{g} (低分)" if g == N_GROUPS else f"Q{g}")
    ax.plot(dates_used[:len(cum)], cum, label=label, color=palette[g-1], lw=1.6)

ax.axhline(0, color="black", lw=0.6, ls="--")
ax.set_title("40-Decile Cumulative Return (2025–2026, factor_predict.py flow, ~20 stocks/group)", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Cumulative Return")
ax.legend(title="Decile (Q1=highest pred)", loc="upper left", ncol=4, fontsize=7)
plt.tight_layout()
ax.set_xlim(left=pd.Timestamp("2025-01-01"), right=pd.Timestamp("2026-12-31"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
out = os.path.join(BASE, "data", "quantile_return_chart.png")
plt.savefig(out, dpi=140)
print(f"已保存: {out}")

print(f"\n{'分组':<8} {'累积收益':>10}")
print("-"*22)
for g in list(range(1, N_GROUPS+1)):
    cum = np.cumprod(1 + np.array(group_daily[g]))[-1] - 1
    if g in [1,5,10,15,20,25,30,35,40] or g == N_GROUPS:
        tag = " (最高分)" if g == 1 else (" (最低分)" if g == N_GROUPS else "")
        print(f"Q{g:<7} {cum:>9.2%}{tag}")
print(f"\nQ1-Q40 收益差: {(np.cumprod(1+np.array(group_daily[1]))[-1]-1) - (np.cumprod(1+np.array(group_daily[N_GROUPS]))[-1]-1):.2%}")
