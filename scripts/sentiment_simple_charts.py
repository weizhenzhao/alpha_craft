#!/usr/bin/env python3
"""
情绪指标 → 大盘收益：极简柱状图（每指标一张图）

每张图只回答一个问题：
  当这个指标处在历史第 N 档（1=最低5%，20=最高5%）时，
  之后 22 个交易日沪深300平均涨了多少？

输出到 docs/sentiment_timing_study/simple/quantile_<指标>.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sentiment_timing_study import (  # noqa: E402
    FWD, N_BINS, ROLL, load_data, method_quantile, rolling_quantile_bin,
)

OUT = ROOT / "docs" / "sentiment_timing_study" / "simple"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "PingFang SC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

INDICATORS = [
    ("涨停股占比", "涨停股占比", "#d62728"),
    ("创一年新高占比", "创一年新高占比", "#9467bd"),
    ("融资余额(亿元)", "融资余额", "#1f77b4"),
    ("融资买入占比", "融资买入占比", "#2ca02c"),
    ("换手率(估)", "换手率(估)", "#ff7f0e"),
    ("动量100_20", "100-20动量", "#8c564b"),
    ("融资净买入占比", "融资净买入占比", "#e377c2"),
    ("主力净流入占比", "主力净流入占比", "#17becf"),
]

# 研究结论（来自 summary.md，用于图标题一句话）
CONCLUSION = {
    "涨停股占比": "结论：位置高低和未来收益没关系",
    "创一年新高占比": "结论：弱关系，低位略偏多",
    "融资余额(亿元)": "结论：低位→未来涨得多；趋势冲高→未来涨得少（存量，长期高位）",
    "融资买入占比": "结论：弱关系，低位略偏多",
    "换手率(估)": "结论：正相关，量能放大时大盘同步偏强（同步指标）",
    "动量100_20": "结论：高动量→之后均值回归（涨得少甚至跌）",
    "融资净买入占比": "结论：流量指标，看杠杆资金边际增减（待验证）",
    "主力净流入占比": "结论：流量指标，看主力资金方向（待验证）",
}


def chart_one(df: pd.DataFrame, col: str, label: str, color: str, out: Path) -> None:
    g, meta = method_quantile(df, col)
    # 当前所处档位（rolling_quantile_bin 返回的已经是 1..20 档位，不是 0-1 分位）
    q = rolling_quantile_bin(df[col])
    q_valid = q.dropna()
    cur_bin = int(q_valid.iloc[-1]) if len(q_valid) else None
    cur_q = (cur_bin / N_BINS) if cur_bin else None  # 转回 0-1 分位用于显示
    cur_date = df["交易日期"].dropna().iloc[-1].strftime("%Y-%m-%d")

    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    bins = g.index.tolist()
    means = (g["mean"] * 100).tolist()
    # 颜色：低档蓝、高档红、中间灰
    bar_colors = ["#3498db" if b <= 3 else ("#e74c3c" if b >= 18 else "#b0b8c0") for b in bins]
    ax.bar(bins, means, width=0.75, color=bar_colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="gray", lw=0.8, ls="--")

    # 标注当前档位
    if cur_bin and cur_bin in bins:
        ax.axvline(cur_bin, color="#2c3e50", lw=2, ls="-.")
        ax.annotate(
            f"现在：第{cur_bin}档\n(历史{cur_q*100:.0f}%分位)\n{cur_date}",
            xy=(cur_bin, means[bins.index(cur_bin)]),
            xytext=(cur_bin + 1.5, max(means) * 0.85 if max(means) > 0 else min(means) * 0.5),
            fontsize=10, color="#2c3e50", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.2),
        )

    ax.set_xlabel("历史分位档位（1=最低5%  20=最高5%）", fontsize=12)
    ax.set_ylabel("之后22日沪深300平均涨跌 (%)", fontsize=12)
    ax.set_title(f"{label}：位置高低 → 未来一个月大盘涨多少？\n{CONCLUSION[col]}",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(bins)
    ax.set_xticklabels([str(b) for b in bins], fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    # 图例说明颜色
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="#3498db", label="最低3档（历史低位）"),
            Patch(facecolor="#e74c3c", label="最高3档（历史高位）"),
            Patch(facecolor="#b0b8c0", label="中间档"),
        ],
        loc="best", frameon=False, fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}  当前第{cur_bin}档")


def main() -> None:
    df = load_data()
    print(f"样本: {df['交易日期'].min().date()} ~ {df['交易日期'].max().date()}  共 {len(df)} 日")
    print(f"生成 6 张极简柱状图 → {OUT}")
    for col, label, color in INDICATORS:
        chart_one(df, col, label, color, OUT / f"quantile_{label}.png")
    print("完成")


if __name__ == "__main__":
    main()
