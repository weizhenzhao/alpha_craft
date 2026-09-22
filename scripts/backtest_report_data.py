#!/usr/bin/env python
"""读取所有回测 equity CSV，计算指标，输出 JSON 供 HTML 报告使用。"""
import os, sys, json
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_DIR = os.path.join(ROOT, "data", "sim")
OUT_JSON = os.path.join(ROOT, "docs", "sentiment_timing_study", "backtest_data.json")

CONFIGS = [
    ("基线（无门控）", "portfolio_sim_csi300_timing_pct_h2_s0t8r0_equity.csv"),
    ("融资净买入 mf0.25", "portfolio_sim_csi300_timing_pct_h2_s0t8r0_mf25_equity.csv"),
    ("4指标组合 or", "portfolio_sim_csi300_timing_pct_h2_s0t8r0_compor2h80l25_equity.csv"),
    ("4指标组合 vote2", "portfolio_sim_csi300_timing_pct_h2_s0t8r0_compvote2h80l25_equity.csv"),
    ("4指标组合 vote3", "portfolio_sim_csi300_timing_pct_h2_s0t8r0_compvote3h80l25_equity.csv"),
]

def calc_metrics(path):
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["dt"])
    nav = df.set_index("dt")["nav"]
    ret = nav.pct_change().dropna()
    n_days = len(df)
    annual = float(nav.iloc[-1] ** (252 / max(n_days, 1)) - 1)
    dd = nav / nav.cummax() - 1
    max_dd = float(dd.min())
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if len(ret) > 1 and ret.std() > 0 else 0
    calmar = annual / abs(max_dd) if max_dd < 0 else 0
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    return {
        "dates": nav.index.strftime("%Y-%m-%d").tolist(),
        "nav": [round(float(v), 6) for v in nav.values],
        "dd": [round(float(v) * 100, 4) for v in dd.values],
        "final_nav": round(float(nav.iloc[-1]), 4),
        "total_return": round(float(nav.iloc[-1] - 1) * 100, 2),
        "annualized": round(annual * 100, 2),
        "max_drawdown": round(max_dd * 100, 2),
        "sharpe": round(sharpe, 4),
        "calmar": round(calmar, 4),
        "peak_date": peak.strftime("%Y-%m-%d"),
        "trough_date": trough.strftime("%Y-%m-%d"),
        "n_days": n_days,
    }

results = []
for name, fn in CONFIGS:
    path = os.path.join(SIM_DIR, fn)
    if not os.path.exists(path):
        print(f"skip: {fn}")
        continue
    m = calc_metrics(path)
    m["name"] = name
    results.append(m)
    print(f"{name}: 年化={m['annualized']}% 回撤={m['max_drawdown']}% 夏普={m['sharpe']}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False)
print(f"\nsaved: {OUT_JSON}")
