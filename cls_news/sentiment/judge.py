#!/usr/bin/env python3
"""Rule-based positive/negative labels from keyword hits in cls_stock_analysis_vllm_async CSVs.

正向/负向关键词见 cls_news/sentiment/lexicon.py（含个股高收益词 GEGU_POSITIVE_KEYWORDS）。
对每条「新闻 × 股票」行，在 title + content 中做子串匹配，综合两类命中给出 keyword_sentiment。
负向词优先：只要命中负向词即判 negative；否则命中正向词判 positive；否则 neutral。

本脚本不读取行情。若需「发布日后首个交易日」涨跌幅，请用同目录下
impact_next_day_return.py / next_day_stats.py（默认行情 data/iFinD_stock_tol.csv）。
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent.parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.paths import JUDGED_CSV, MARKET_CSV, PROJECT_ROOT  # noqa: E402
from cls_news.sentiment.lexicon import get_lexicon  # noqa: E402

_ROOT = PROJECT_ROOT

# 与 cls_impact_next_day_return.load_predictions 一致：只保留 per-stock confidence 严格大于该值的行
MIN_CONFIDENCE = 0.8


def _hits(text: str, keywords: tuple[str, ...]) -> list[str]:
    return [kw for kw in keywords if kw in text]


def classify(pos_hits: list[str], neg_hits: list[str]) -> str:
    if neg_hits:
        return "negative"
    if pos_hits:
        return "positive"
    return "neutral"


def keyword_sentiment_from_title_content(
    title: object,
    content: object,
    *,
    flow: str = "stock",
) -> dict[str, str]:
    """与 analyze.flatten_results 一致：title + content 子串匹配，返回三列字典。"""
    pos_kw, neg_kw = get_lexicon(flow)
    t = "" if title is None else str(title)
    c = "" if content is None else str(content)
    text = (t.strip() + "\n" + c.strip()).strip()
    pos_hits = _hits(text, pos_kw)
    neg_hits = _hits(text, neg_kw)
    return {
        "keyword_positive_hits": "|".join(pos_hits),
        "keyword_negative_hits": "|".join(neg_hits),
        "keyword_sentiment": classify(pos_hits, neg_hits),
    }


def impact_agrees_keyword(impact: object, keyword_sentiment: str) -> str:
    """模型 impact 与 keyword_sentiment 是否一致（positive/negative 可比）。"""
    if keyword_sentiment in ("neutral", "mixed"):
        return "n/a"
    im = str(impact).strip().lower()
    if im not in ("positive", "negative"):
        return "n/a"
    return "yes" if im == keyword_sentiment else "no"


def load_cls_rows(cls_dir: str, *, min_confidence: float | None = None) -> pd.DataFrame:
    """加载新闻-股票关联数据。支持：
    - cls_stock_analysis_vllm_async/*_stocks.csv (LLM分析，含confidence, impact)
    - data/cls_news_main_business.csv (主营业务匹配，无confidence/impact，有next_day_pct等)
    """
    import os
    p = Path(cls_dir)
    # 如果传入的是文件路径而非目录，直接读取
    if p.is_file():
        paths = [str(p)]
    else:
        paths = sorted(glob.glob(os.path.join(cls_dir, "*_stocks.csv")))
        # 也支持直接匹配 csv 文件（如 cls_news_main_business.csv）
        if not paths:
            paths = sorted(glob.glob(os.path.join(cls_dir, "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No CSV found under {cls_dir}")
    dfs = [pd.read_csv(p, low_memory=False) for p in paths]
    df = pd.concat(dfs, ignore_index=True)

    # 统一列名兼容（news_id / id）
    if "news_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "news_id"})

    # confidence 过滤（仅 LLM 输出有该列；主营业务匹配文件无此列，不过滤）
    mc = min_confidence if min_confidence is not None else MIN_CONFIDENCE
    if "confidence" in df.columns:
        conf = pd.to_numeric(df["confidence"], errors="coerce")
        n_before = len(df)
        df = df[conf > mc].reset_index(drop=True)
        print(f"--- confidence filter (>{mc}): {n_before} -> {len(df)} rows ---")
    else:
        print(f"--- no 'confidence' column, skip confidence filter ({len(df)} rows) ---")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Keyword-based sentiment per news×stock row.")
    ap.add_argument(
        "--cls-dir",
        default=str(_ROOT / "news_out" / "cls_stock_analysis_vllm_async"),
        help="Directory containing *_stocks.csv (or single CSV file path)",
    )
    ap.add_argument(
        "--input-csv",
        default=None,
        help="Direct input CSV path (e.g., data/cls_news_main_business.csv), overrides --cls-dir",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help=f"Confidence threshold (default {MIN_CONFIDENCE} if not set). Only applies when 'confidence' column exists.",
    )
    ap.add_argument(
        "--flow",
        choices=("stock", "industry", "macro"),
        default="stock",
        help="词表类型：industry 使用行业专用 HANGYE_NEGATIVE_KEYWORDS",
    )
    ap.add_argument(
        "--output",
        default=str(JUDGED_CSV),
        help="Output CSV path",
    )
    args = ap.parse_args()

    pos_kw, neg_kw = get_lexicon(args.flow)

    # 优先使用 --input-csv，否则用 --cls-dir
    input_path = os.path.abspath(args.input_csv) if args.input_csv else os.path.abspath(args.cls_dir)
    out_path = os.path.abspath(args.output)

    df = load_cls_rows(input_path, min_confidence=args.min_confidence)
    t = df["title"].fillna("").astype(str)
    c = df["content"].fillna("").astype(str)
    text = (t + "\n" + c).str.strip()

    pos_series = text.map(lambda s: _hits(s, pos_kw))
    neg_series = text.map(lambda s: _hits(s, neg_kw))

    df["keyword_positive_hits"] = pos_series.map(lambda xs: "|".join(xs))
    df["keyword_negative_hits"] = neg_series.map(lambda xs: "|".join(xs))
    df["keyword_sentiment"] = [
        classify(p, n) for p, n in zip(pos_series.tolist(), neg_series.tolist())
    ]

    if "impact" in df.columns:
        df["impact_agrees_keyword"] = [
            impact_agrees_keyword(i, k) for i, k in zip(df["impact"], df["keyword_sentiment"])
        ]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(df)} rows -> {out_path}")
    print(df["keyword_sentiment"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
