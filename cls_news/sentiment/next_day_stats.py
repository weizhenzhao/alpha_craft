#!/usr/bin/env python3
"""按关键词情感（正向词命中 / 负向词命中）分组，统计「发布日之后首个交易日」涨跌幅均值等指标。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

_SRCDT = Path(__file__).resolve().parent
_PROJECT = _SRCDT.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.paths import JUDGED_CSV, MARKET_CSV, SUMMARY_CSV  # noqa: E402
from cls_news.sentiment.impact_next_day_return import load_market_subset, map_next_trading_metrics  # noqa: E402
from cls_news.sentiment.judge import _hits, classify, load_cls_rows  # noqa: E402
from cls_news.sentiment.lexicon import get_lexicon  # noqa: E402

_ROOT = _PROJECT


def attach_keyword_sentiment(df: pd.DataFrame, *, flow: str = "stock") -> pd.DataFrame:
    pos_kw, neg_kw = get_lexicon(flow)
    t = df["title"].fillna("").astype(str)
    c = df["content"].fillna("").astype(str)
    text = (t + "\n" + c).str.strip()
    pos_series = text.map(lambda s: _hits(s, pos_kw))
    neg_series = text.map(lambda s: _hits(s, neg_kw))
    out = df.copy()
    out["keyword_sentiment"] = [
        classify(p, n) for p, n in zip(pos_series.tolist(), neg_series.tolist())
    ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cls-dir",
        default=str(_ROOT / "news_out" / "cls_stock_analysis_vllm_async"),
        help="Directory with *_stocks.csv (or single CSV file path)",
    )
    ap.add_argument(
        "--input-csv",
        default=None,
        help="Direct input CSV path (e.g., data/cls_news_main_business.csv), overrides --cls-dir",
    )
    ap.add_argument(
        "--market",
        default=str(MARKET_CSV),
        help="iFinD daily quotes CSV (代码、时间、涨跌幅(%)). Only used if input lacks 'next_day_pct'",
    )
    ap.add_argument(
        "--output-summary",
        default=str(SUMMARY_CSV),
        help="Write groupby summary CSV",
    )
    ap.add_argument(
        "--flow",
        choices=("stock", "industry", "macro"),
        default="stock",
        help="词表类型：industry 使用行业专用 HANGYE_NEGATIVE_KEYWORDS",
    )
    args = ap.parse_args()

    # 优先使用 --input-csv
    input_path = os.path.abspath(args.input_csv) if args.input_csv else os.path.abspath(args.cls_dir)
    market_path = os.path.abspath(args.market)

    df = load_cls_rows(input_path)
    df = attach_keyword_sentiment(df, flow=args.flow)
    df["publish_date"] = pd.to_datetime(df["publish_date"], errors="coerce").dt.normalize()
    entity_col = "code" if "code" in df.columns else ("industry" if "industry" in df.columns else "index_id")
    df = df.dropna(subset=["publish_date", entity_col])

    # 如果输入已有 next_day_pct，直接使用；否则从行情关联
    if "next_day_pct" in df.columns:
        print("--- using existing 'next_day_pct' from input ---")
        pred = df
        matched = pd.to_numeric(pred["next_day_pct"], errors="coerce").notna()
    else:
        codes = set(df["code"].astype(str).unique())
        min_mkt = df["publish_date"].min() - pd.Timedelta(days=1)
        mkt = load_market_subset(market_path, min_mkt, codes)

        pred = df
        pred["next_day_pct"], _ = map_next_trading_metrics(pred, mkt)
        matched = pred["next_day_pct"].notna()

    sub = pred.loc[matched].copy()

    print("--- 样本与匹配 ---")
    print(f"总行数: {len(pred)}")
    print(f"有下一交易日行情: {matched.sum()} ({100 * matched.mean():.2f}%)")

    g = sub.groupby("keyword_sentiment")["next_day_pct"]
    summary = g.agg(count="count", mean="mean", median="median", std="std").sort_index()

    print("\n--- 按 keyword_sentiment 的次日涨跌幅(%) ---")
    print(summary.to_string(float_format=lambda x: f"{x:.6f}" if pd.notna(x) else ""))

    # 负向词优先：positive=仅正向词；negative=含任意负向词
    pos_only = sub[sub["keyword_sentiment"] == "positive"]["next_day_pct"]
    neg_only = sub[sub["keyword_sentiment"] == "negative"]["next_day_pct"]
    print("\n--- 正向词命中（keyword_sentiment=positive）---")
    print(f"  n={len(pos_only)}  平均收益率(%)={pos_only.mean():.6f}  中位数={pos_only.median():.6f}")
    print("\n--- 负向词命中（keyword_sentiment=negative）---")
    print(f"  n={len(neg_only)}  平均收益率(%)={neg_only.mean():.6f}  中位数={neg_only.median():.6f}")

    if len(pos_only) and len(neg_only):
        diff = pos_only.mean() - neg_only.mean()
        print(f"\n--- 平均收益率差（positive - negative）: {diff:.6f} %")

    out_path = os.path.abspath(args.output_summary)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    summary.to_csv(out_path, encoding="utf-8-sig")
    print(f"\n已写入汇总表: {out_path}")


if __name__ == "__main__":
    main()
