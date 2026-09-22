#!/usr/bin/env python3
"""
情绪指标择时有效性分析（复现平安证券报告两套框架，基准=沪深300）

方法一：历史分位数法（看"位置"）
  - 每日指标在滚动 1000 交易日窗口内的分位数，分 20 档
  - 统计各档之后未来 22 日（约1个月）沪深300累计收益
方法二：长短期均线法（看"趋势"）
  - 差值 = MA20 - MA60（另测 MA20-MA40 / MA20-MA120）
  - 差值再取滚动 1000 日分位数分 20 档（消除指标量纲漂移，与报告"分档"一致）
  - 统计各档未来 22 日收益

指标（data/csi300_jq/csi300_sentiment_daily.csv + panel 计算）:
  1. 涨停股占比          limit_up_ratio
  2. 创一年新高占比      high_250d_ratio
  3. 融资余额(亿元)      margin_balance_yi
  4. 融资买入占比        margin_buy_ratio
  5. 换手率(估)          panel 成交额/总市值 按日均值（成交额(亿元)/市值需要总市值，
                          用 sentiment 的 成交额(亿元) / panel 指数点位不可行 →
                          直接用 成交额(亿元)/融资余额 无意义 → 改用 panel 逐日
                          sum(成交量)/sum(流通股) 不可得，最终用 成交额(亿元) 的
                          1000 日分位作为"量能位置"的替代口径，并在图注中说明）
  6. 100-20 动量         沪深300 close/close.shift(100... wait → close_t/close_{t-100} 至
                          close_t/close_{t-20}：momentum = close.shift(20) / close.shift(100) - 1

产出:
  docs/sentiment_timing_study/
    quantile_{key}.png    分位数法散点+均值线
    ma_{key}.png          均线法散点+均值线
    summary.md            全部指标两种方法的斜率/显著性/结论表
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "sentiment_timing_study"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "PingFang SC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FWD = 22          # 未来收益窗口（交易日）
ROLL = 1000       # 分位数滚动窗口
N_BINS = 20       # 分档数


# ----------------------------------------------------------------------
# 数据准备
# ----------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    sent = pd.read_csv(ROOT / "data/csi300_jq/csi300_sentiment_daily.csv", encoding="utf-8-sig")
    sent["交易日期"] = pd.to_datetime(sent["交易日期"])
    idx = pd.read_csv(ROOT / "data/csi300_jq/csi300_jq_index_daily.csv", encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"])
    idx = idx.rename(columns={"trade_date": "交易日期", "close": "指数收盘"})

    df = sent.merge(idx[["交易日期", "指数收盘"]], on="交易日期", how="inner").sort_values("交易日期").reset_index(drop=True)

    # 换手率(估)：成分股总成交额 / 指数总市值不可得 → 用 成交额(亿元)/融资余额 无意义
    # 采用最接近报告"换手率"的口径：成交额 / 总市值。总市值用 panel 逐日均值得不到（csv 只有成分股行），
    # 改读本地 panel 聚合（快，只读 2 列）。
    panel = pd.read_csv(
        ROOT / "data/csi300_jq/csi300_jq_stock_daily.csv",
        usecols=["dt", "总市值(万元)", "成交量(万股)"],
        encoding="utf-8-sig",
    )
    panel["dt"] = pd.to_datetime(panel["dt"].astype(str).str[:10])
    g = panel.groupby("dt").agg(总市值亿=("总市值(万元)", lambda s: s.sum() / 1e4),
                                成交量亿股=("成交量(万股)", lambda s: s.sum() / 1e4))
    df = df.merge(g, left_on="交易日期", right_index=True, how="left")
    # 换手率(估) ≈ 成交量 / 总股本；总股本用 总市值/收盘价 不可行（指数点位≠股价）。
    # 退而求其次：成交额/总市值（量能换手近似），报告的换手率也是成交额/流通市值 口径
    df["换手率(估)"] = df["成交额(亿元)"] / df["总市值亿"]

    # 100-20 动量：t-20 到 t-100 期间的指数收益（报告口径：剔除近20日的100日动量）
    c = df["指数收盘"]
    df["动量100_20"] = c.shift(20) / c.shift(100) - 1

    # 主力净流入占比 = 主力净流入 / 成交额（流量指标，比融资余额存量敏感）
    if "主力净流入(亿元)" in df.columns and "成交额(亿元)" in df.columns:
        df["主力净流入占比"] = pd.to_numeric(df["主力净流入(亿元)"], errors="coerce") / \
                               pd.to_numeric(df["成交额(亿元)"], errors="coerce")
    else:
        df["主力净流入占比"] = np.nan

    # 融券净卖出量 = 融券卖出量 - 融券偿还量（流量指标，看做空边际方向）
    if "融券卖出量(万股)" in df.columns and "融券偿还量(万股)" in df.columns:
        df["融券净卖出量(万股)"] = pd.to_numeric(df["融券卖出量(万股)"], errors="coerce") - \
                                    pd.to_numeric(df["融券偿还量(万股)"], errors="coerce")
    else:
        df["融券净卖出量(万股)"] = np.nan

    # 成交额变化率（量比）：当日成交额 / 过去60日均值 - 1（量能趋势，消除规模增长）
    amt = pd.to_numeric(df.get("成交额(亿元)"), errors="coerce")
    df["成交额变化率"] = amt / amt.rolling(60).mean() - 1

    return df


# ----------------------------------------------------------------------
# 方法一：历史分位数法
# ----------------------------------------------------------------------
def rolling_quantile_bin(s: pd.Series, roll: int = ROLL, n_bins: int = N_BINS) -> pd.Series:
    """滚动分位数 → 1..n_bins 档。窗口不足或值缺失 → NaN。"""
    q = s.rolling(roll, min_periods=int(roll * 0.8)).apply(lambda x: (x.iloc[:-1] < x.iloc[-1]).mean(), raw=False)
    binned = np.ceil(q * n_bins)
    return pd.Series(binned, index=s.index)


def method_quantile(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, dict]:
    """返回 (每档统计表, 元信息)。future = 未来22日指数累计收益。"""
    fwd = df["指数收盘"].shift(-FWD) / df["指数收盘"] - 1
    binned = rolling_quantile_bin(df[col])
    sub = pd.DataFrame({"bin": binned, "fwd": fwd}).dropna()
    sub["bin"] = sub["bin"].astype(int)
    g = sub.groupby("bin")["fwd"].agg(["mean", "median", "count", "std"])
    g["t"] = g["mean"] / (g["std"] / np.sqrt(g["count"]))  # 简易 t 值
    # 分位数首尾两档均值差（"低档-高档"差异）与方向
    lo = g.loc[g.index <= 3, "mean"].mean() if (g.index <= 3).any() else np.nan
    hi = g.loc[g.index >= N_BINS - 2, "mean"].mean() if (g.index >= N_BINS - 2).any() else np.nan
    meta = {
        "n_samples": int(len(sub)),
        "lo_mean": float(lo), "hi_mean": float(hi),
        "spread": float(lo - hi),
        # 相关性：档位 vs 收益（Spearman 更稳）
        "spearman": float(sub["bin"].corr(sub["fwd"], method="spearman")),
    }
    return g, meta


# ----------------------------------------------------------------------
# 方法二：长短期均线法
# ----------------------------------------------------------------------
def method_ma(df: pd.DataFrame, col: str, short: int = 20, long: int = 60) -> tuple[pd.DataFrame, dict]:
    """diff = MA(short) - MA(long)，diff 再取滚动分位分 20 档。"""
    diff = df[col].rolling(short).mean() - df[col].rolling(long).mean()
    fwd = df["指数收盘"].shift(-FWD) / df["指数收盘"] - 1
    binned = rolling_quantile_bin(diff)
    sub = pd.DataFrame({"bin": binned, "fwd": fwd}).dropna()
    sub["bin"] = sub["bin"].astype(int)
    g = sub.groupby("bin")["fwd"].agg(["mean", "median", "count", "std"])
    g["t"] = g["mean"] / (g["std"] / np.sqrt(g["count"]))
    lo = g.loc[g.index <= 3, "mean"].mean() if (g.index <= 3).any() else np.nan
    hi = g.loc[g.index >= N_BINS - 2, "mean"].mean() if (g.index >= N_BINS - 2).any() else np.nan
    meta = {
        "n_samples": int(len(sub)),
        "lo_mean": float(lo), "hi_mean": float(hi),
        "spread": float(lo - hi),
        "spearman": float(sub["bin"].corr(sub["fwd"], method="spearman")),
    }
    return g, meta


# ----------------------------------------------------------------------
# 画图
# ----------------------------------------------------------------------
def plot_result(sub_points: pd.DataFrame, g: pd.DataFrame, title: str, path: Path,
                ylabel: str = "未来22日沪深300累计收益") -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=130)
    rng = np.random.default_rng(42)
    jit = rng.uniform(-0.32, 0.32, len(sub_points))
    ax.scatter(sub_points["bin"] + jit, sub_points["fwd"] * 100, s=9, alpha=0.28,
               color="#7fa8d0", edgecolors="none", label="历史样本")
    ax.plot(g.index, g["mean"] * 100, color="black", lw=2.2, marker="o", ms=4.5,
            label="各档平均收益")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("分位档位（1=历史最低5%，20=历史最高5%）")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    df = load_data()
    print(f"样本区间: {df['交易日期'].min().date()} ~ {df['交易日期'].max().date()}  共 {len(df)} 日")

    indicators = {
        "limit_up_ratio": ("涨停股占比", "涨停股占比"),
        "high_250d_ratio": ("创一年新高占比", "创一年新高占比"),
        "margin_balance_yi": ("融资余额(亿元)", "融资余额"),
        "margin_buy_ratio": ("融资买入占比", "融资买入占比"),
        "换手率(估)": ("换手率(估)", "换手率(估)（成交额/总市值）"),
        "动量100_20": ("动量100_20", "100-20动量"),
        "融资净买入占比": ("融资净买入占比", "融资净买入占比"),
        "主力净流入占比": ("主力净流入占比", "主力净流入占比"),
        "融券余量": ("融券余量(万股)", "融券余量"),
        "融券净卖出量": ("融券净卖出量(万股)", "融券净卖出量"),
        "成交额": ("成交额(亿元)", "成交额"),
        "成交额变化率": ("成交额变化率", "成交额变化率(量比)"),
    }

    rows = []
    for key, (col, label) in indicators.items():
        s = df[col]
        # ---- 方法一：分位数 ----
        g, meta = method_quantile(df, col)
        fwd = df["指数收盘"].shift(-FWD) / df["指数收盘"] - 1
        binned = rolling_quantile_bin(s)
        pts = pd.DataFrame({"bin": binned, "fwd": fwd}).dropna()
        pts["bin"] = pts["bin"].astype(int)
        plot_result(pts, g, f"{label}｜历史分位数法（位置）→ 未来22日收益", OUT / f"quantile_{key}.png")
        rows.append({"指标": label, "方法": "分位数(位置)", **{k: meta[k] for k in ("n_samples", "lo_mean", "hi_mean", "spread", "spearman")}})

        # ---- 方法二：均线（20-60 为主，附 20-40 / 20-120）----
        for short, long_ in [(20, 40), (20, 60), (20, 120)]:
            g2, meta2 = method_ma(df, col, short, long_)
            diff = s.rolling(short).mean() - s.rolling(long_).mean()
            binned2 = rolling_quantile_bin(diff)
            pts2 = pd.DataFrame({"bin": binned2, "fwd": fwd}).dropna()
            pts2["bin"] = pts2["bin"].astype(int)
            tag = f"{short}-{long_}"
            plot_result(pts2, g2, f"{label}｜均线法 MA{short}-MA{long_}（趋势）→ 未来22日收益",
                        OUT / f"ma_{key}_{tag.replace('-', '_')}.png")
            if (short, long_) == (20, 60):
                rows.append({"指标": label, "方法": "均线20-60(趋势)", **{k: meta2[k] for k in ("n_samples", "lo_mean", "hi_mean", "spread", "spearman")}})

    res = pd.DataFrame(rows)
    res["低档均值%"] = (res["lo_mean"] * 100).round(2)
    res["高档均值%"] = (res["hi_mean"] * 100).round(2)
    res["低-高差%"] = (res["spread"] * 100).round(2)
    res["Spearman"] = res["spearman"].round(3)
    res["样本数"] = res["n_samples"]

    # 结论标注
    def verdict(r):
        sp, spread = r["Spearman"], r["低-高差%"]
        if abs(sp) < 0.05 and abs(spread) < 1.0:
            return "无显著关系"
        if sp > 0.05:
            return "正相关（位置/趋势高→未来收益高）"
        if sp < -0.05:
            return "负相关（高→未来收益低）"
        return "弱关系"
    res["结论"] = res.apply(verdict, axis=1)

    md = ["# 情绪指标择时有效性分析（沪深300，复现报告两套框架）\n",
          f"- 样本：{df['交易日期'].min().date()} ~ {df['交易日期'].max().date()}（{len(df)} 交易日，滚动1000日分位×20档）",
          "- 方法一：指标滚动1000日分位数分20档 → 各档未来22日沪深300收益",
          "- 方法二：MA20-MA60 差值再取滚动分位分20档 → 各档未来22日收益",
          "- 低/高档均值 = 第1-3档 / 第18-20档的平均未来收益；Spearman = 档位与收益的秩相关\n",
          res[["指标", "方法", "样本数", "低档均值%", "高档均值%", "低-高差%", "Spearman", "结论"]].to_markdown(index=False),
          "\n## 图表清单\n",
          "分位数法：`quantile_<指标>.png`；均线法：`ma_<指标>_20_40/20_60/20_120.png`（每指标3组均线参数）\n"]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    res.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")

    print(res[["指标", "方法", "样本数", "低档均值%", "高档均值%", "低-高差%", "Spearman", "结论"]].to_string(index=False))
    print(f"\n产出 → {OUT}")


if __name__ == "__main__":
    main()
