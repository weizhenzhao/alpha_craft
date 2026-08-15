#!/usr/bin/env python3
"""将 keyword_sentiment 按日期聚合后，关联到行业日度等权涨跌幅面板。

输入：cls_keyword_sentiment_judged_industry.csv（新闻×行业）
输出：行业×交易日 面板 + 情感特征（无新闻的交易日 kw_has_news=0）

关联键：(industry, trade_date)。涨跌幅来自 getMktEqud 成分股等权平均（见 returns_panel.py）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_PKG = Path(__file__).resolve().parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.paths import (  # noqa: E402
    JUDGED_INDUSTRY_CSV,
    SENTIMENT_INDUSTRY_CSV,
    STOCK_MB_CSV,
    UNIVERSE_CSV,
)
from cls_news.returns_panel import build_return_panels, entity_series_to_dataframe  # noqa: E402

SENTIMENT_NUM = {"positive": 1, "neutral": 0, "negative": -1}


def aggregate_sentiment(judged: pd.DataFrame, *, date_key: str) -> pd.DataFrame:
    """按 (industry, trade_date) 聚合 keyword_sentiment。"""
    if date_key not in judged.columns:
        raise ValueError(f"date_key={date_key!r} not in judged columns")
    if "industry" not in judged.columns:
        raise SystemExit("judged CSV 缺少 industry 列，请使用行业流水线产出")

    df = judged.copy()
    df["trade_date"] = pd.to_datetime(df[date_key], errors="coerce").dt.normalize()
    df = df.dropna(subset=["trade_date", "industry"])
    if df.empty:
        return pd.DataFrame()

    df["sentiment_num"] = df["keyword_sentiment"].map(SENTIMENT_NUM).fillna(0).astype(int)
    df["is_pos"] = (df["keyword_sentiment"] == "positive").astype(int)
    df["is_neg"] = (df["keyword_sentiment"] == "negative").astype(int)
    df["is_neu"] = (df["keyword_sentiment"] == "neutral").astype(int)
    df["_sort_time"] = pd.to_datetime(df.get("publish_time"), errors="coerce")
    df["_sort_time"] = df["_sort_time"].fillna(df["trade_date"])

    agg = (
        df.groupby(["industry", "trade_date"], as_index=False)
        .agg(
            kw_news_count=("news_id", "nunique"),
            kw_sent_pos=("is_pos", "sum"),
            kw_sent_neg=("is_neg", "sum"),
            kw_sent_neu=("is_neu", "sum"),
            kw_sentiment_score=("sentiment_num", "mean"),
        )
    )

    def _dominant(row: pd.Series) -> str:
        if row["kw_sent_neg"] > 0 and row["kw_sent_neg"] >= row["kw_sent_pos"]:
            return "negative"
        if row["kw_sent_pos"] > 0:
            return "positive"
        if row["kw_sent_neu"] > 0:
            return "neutral"
        return "none"

    agg["kw_sentiment_dom"] = agg.apply(_dominant, axis=1)
    last_idx = df.sort_values("_sort_time").groupby(["industry", "trade_date"], sort=False).tail(1)
    last = last_idx[["industry", "trade_date", "keyword_sentiment"]].rename(
        columns={"keyword_sentiment": "kw_sentiment_last"}
    )
    agg = agg.merge(last, on=["industry", "trade_date"], how="left")
    agg["kw_has_news"] = 1
    return agg


def load_industry_panel(
    universe_csv: Path,
    mb_csv: Path,
    *,
    industries: set[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    industry_panel, _ = build_return_panels(universe_csv, mb_csv, start, end)
    panel = entity_series_to_dataframe(industry_panel, entity_col="industry")
    if panel.empty:
        return panel
    panel = panel[(panel["trade_date"] >= start) & (panel["trade_date"] <= end)]
    panel = panel[panel["industry"].isin(industries)]
    return panel.reset_index(drop=True)


def attach_sentiment(panel: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    merged = panel.merge(features, on=["industry", "trade_date"], how="left")
    merged["kw_has_news"] = merged["kw_has_news"].fillna(0).astype(int)
    for col in ("kw_news_count", "kw_sent_pos", "kw_sent_neg", "kw_sent_neu"):
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(int)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach keyword_sentiment to industry daily return panel.")
    ap.add_argument("--judged-csv", type=Path, default=JUDGED_INDUSTRY_CSV)
    ap.add_argument("--universe-csv", type=Path, default=UNIVERSE_CSV)
    ap.add_argument("--mb-csv", type=Path, default=STOCK_MB_CSV)
    ap.add_argument(
        "--date-key",
        choices=("publish_date", "next_trade_date", "analysis_anchor_date"),
        default="analysis_anchor_date",
        help="情感特征对齐日期：analysis_anchor_date=决策窗口日（默认）；publish_date=发布日；next_trade_date=首个交易日",
    )
    ap.add_argument("--output", type=Path, default=SENTIMENT_INDUSTRY_CSV)
    ap.add_argument("--news-only", action="store_true", help="只保留有新闻情感特征的行")
    args = ap.parse_args()

    judged = pd.read_csv(args.judged_csv, low_memory=False)
    if "keyword_sentiment" not in judged.columns:
        raise SystemExit("judged CSV 缺少 keyword_sentiment，请先跑 judge 步骤")

    features = aggregate_sentiment(judged, date_key=args.date_key)
    if features.empty:
        raise SystemExit("无有效情感特征可聚合")

    industries = set(features["industry"].astype(str).unique())
    start = features["trade_date"].min()
    end = features["trade_date"].max()

    print(f"--- 情感特征: {len(features)} 个 (industry, date) ---")
    print(f"    日期: {start.date()} ~ {end.date()}, 行业数: {len(industries)}")
    print(f"    date_key={args.date_key}")

    panel = load_industry_panel(
        args.universe_csv, args.mb_csv, industries=industries, start=start, end=end
    )
    print(f"--- 行业日度面板: {len(panel)} 行 ---")

    out = attach_sentiment(panel, features)
    if args.news_only:
        out = out[out["kw_has_news"] == 1].copy()

    matched = int(out["kw_has_news"].sum())
    print(
        f"--- 关联结果: {len(out)} 行, 有新闻特征 {matched} 行 "
        f"({100 * matched / max(len(out), 1):.1f}%) ---"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Wrote -> {args.output}")


if __name__ == "__main__":
    main()
