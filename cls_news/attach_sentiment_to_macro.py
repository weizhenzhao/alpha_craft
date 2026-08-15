#!/usr/bin/env python3
"""将 keyword_sentiment 按日期聚合后，关联到中证800日度涨跌幅面板。

输入：cls_keyword_sentiment_judged_macro.csv（新闻×中证800）
输出：指数×交易日 面板 + 情感特征

关联键：(index_id, trade_date)。涨跌幅来自中证800官方 Excel（见 returns_panel.py）。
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
    JUDGED_MACRO_CSV,
    MACRO_INDEX_XLSX,
    SENTIMENT_MACRO_CSV,
)
from cls_news.returns_panel import (  # noqa: E402
    DEFAULT_MACRO_INDEX,
    MACRO_INDICES,
    entity_series_to_dataframe,
    load_macro_index_panel,
)

SENTIMENT_NUM = {"positive": 1, "neutral": 0, "negative": -1}


def _index_name_map() -> dict[str, str]:
    return {k: str(v["name"]) for k, v in MACRO_INDICES.items()}


def aggregate_sentiment(judged: pd.DataFrame, *, date_key: str) -> pd.DataFrame:
    """按 (index_id, trade_date) 聚合 keyword_sentiment。"""
    if date_key not in judged.columns:
        raise ValueError(f"date_key={date_key!r} not in judged columns")
    if "index_id" not in judged.columns:
        raise SystemExit("judged CSV 缺少 index_id 列，请使用宏观流水线产出")

    df = judged.copy()
    df["index_id"] = df["index_id"].astype(str).replace(
        {"ALL_A": DEFAULT_MACRO_INDEX, "SH_MAIN": DEFAULT_MACRO_INDEX,
         "CHINEXT": DEFAULT_MACRO_INDEX, "STAR": DEFAULT_MACRO_INDEX}
    )
    df["trade_date"] = pd.to_datetime(df[date_key], errors="coerce").dt.normalize()
    df = df.dropna(subset=["trade_date", "index_id"])
    if df.empty:
        return pd.DataFrame()

    df["sentiment_num"] = df["keyword_sentiment"].map(SENTIMENT_NUM).fillna(0).astype(int)
    df["is_pos"] = (df["keyword_sentiment"] == "positive").astype(int)
    df["is_neg"] = (df["keyword_sentiment"] == "negative").astype(int)
    df["is_neu"] = (df["keyword_sentiment"] == "neutral").astype(int)
    df["_sort_time"] = pd.to_datetime(df.get("publish_time"), errors="coerce")
    df["_sort_time"] = df["_sort_time"].fillna(df["trade_date"])

    agg = (
        df.groupby(["index_id", "trade_date"], as_index=False)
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
    last_idx = df.sort_values("_sort_time").groupby(["index_id", "trade_date"], sort=False).tail(1)
    last = last_idx[["index_id", "trade_date", "keyword_sentiment"]].rename(
        columns={"keyword_sentiment": "kw_sentiment_last"}
    )
    agg = agg.merge(last, on=["index_id", "trade_date"], how="left")
    agg["kw_has_news"] = 1
    names = _index_name_map()
    agg["index_name"] = agg["index_id"].map(names).fillna(agg["index_id"].astype(str))
    return agg


def load_index_panel(
    index_xlsx: Path,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    index_panel = load_macro_index_panel(index_xlsx, start, end)
    panel = entity_series_to_dataframe(index_panel, entity_col="index_id")
    if panel.empty:
        return panel
    panel = panel[(panel["trade_date"] >= start) & (panel["trade_date"] <= end)]
    names = _index_name_map()
    panel["index_name"] = panel["index_id"].map(names).fillna(panel["index_id"].astype(str))
    return panel.reset_index(drop=True)


def attach_sentiment(panel: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [
        "index_id", "trade_date", "kw_news_count", "kw_sent_pos", "kw_sent_neg", "kw_sent_neu",
        "kw_sentiment_score", "kw_sentiment_dom", "kw_sentiment_last", "kw_has_news",
    ]
    feat = features[feat_cols].copy()
    # 旧数据 index_id=ALL_A 等，统一映射到中证800
    feat["index_id"] = feat["index_id"].replace(
        {"ALL_A": DEFAULT_MACRO_INDEX, "SH_MAIN": DEFAULT_MACRO_INDEX,
         "CHINEXT": DEFAULT_MACRO_INDEX, "STAR": DEFAULT_MACRO_INDEX}
    )
    merged = panel.merge(feat, on=["index_id", "trade_date"], how="left", suffixes=("", "_feat"))
    if "index_name_feat" in merged.columns:
        merged["index_name"] = merged["index_name"].fillna(merged["index_name_feat"])
        merged = merged.drop(columns=["index_name_feat"])
    merged["kw_has_news"] = merged["kw_has_news"].fillna(0).astype(int)
    for col in ("kw_news_count", "kw_sent_pos", "kw_sent_neg", "kw_sent_neu"):
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(int)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach keyword_sentiment to CSI800 daily panel.")
    ap.add_argument("--judged-csv", type=Path, default=JUDGED_MACRO_CSV)
    ap.add_argument("--index-xlsx", type=Path, default=MACRO_INDEX_XLSX)
    ap.add_argument(
        "--date-key",
        choices=("publish_date", "next_trade_date", "analysis_anchor_date"),
        default="analysis_anchor_date",
    )
    ap.add_argument("--output", type=Path, default=SENTIMENT_MACRO_CSV)
    ap.add_argument("--news-only", action="store_true")
    args = ap.parse_args()

    judged = pd.read_csv(args.judged_csv, low_memory=False)
    if "keyword_sentiment" not in judged.columns:
        raise SystemExit("judged CSV 缺少 keyword_sentiment，请先跑 judge 步骤")

    features = aggregate_sentiment(judged, date_key=args.date_key)
    if features.empty:
        raise SystemExit("无有效情感特征可聚合")

    index_ids = set(features["index_id"].astype(str).unique())
    start = features["trade_date"].min()
    end = features["trade_date"].max()

    print(f"--- 情感特征: {len(features)} 个 (index_id, date) ---")
    print(f"    日期: {start.date()} ~ {end.date()}, 指数数: {len(index_ids)}")
    print(f"    date_key={args.date_key}")

    panel = load_index_panel(args.index_xlsx, start=start, end=end)
    print(f"--- 中证800日度面板: {len(panel)} 行 ---")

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
