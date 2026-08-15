#!/usr/bin/env python3
"""将 keyword_sentiment 按日期聚合后，关联到个股日度行情 panel。

行情默认来自 csi800_jq_stock_daily.csv（--universe-csv）。
输入：cls_keyword_sentiment_judged.csv（新闻×股票，含 keyword_sentiment）
输出：行情行 + 情感特征列（无新闻的交易日 kw_has_news=0）

关联键：(代码, trade_date)。trade_date 默认取 publish_date；可选 next_trade_date。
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

from cls_news.paths import JUDGED_CSV, SENTIMENT_MARKET_CSV, UNIVERSE_CSV  # noqa: E402

SENTIMENT_NUM = {"positive": 1, "neutral": 0, "negative": -1}
DEFAULT_OUTPUT = SENTIMENT_MARKET_CSV

PANEL_COLS = [
    "代码",
    "简称",
    "时间",
    "开盘价(元)",
    "最高价(元)",
    "最低价(元)",
    "收盘价(元)",
    "涨跌幅(%)",
    "成交量(万股)",
    "成交金额(万元)",
    "换手率(%)",
]

_NUM_COLS = (
    "涨跌幅(%)",
    "开盘价(元)",
    "最高价(元)",
    "最低价(元)",
    "收盘价(元)",
    "成交量(万股)",
    "成交金额(万元)",
    "换手率(%)",
)

_READ_COLS = frozenset({*PANEL_COLS, "dt"})


def aggregate_sentiment(judged: pd.DataFrame, *, date_key: str) -> pd.DataFrame:
    """按 (code, trade_date) 聚合 keyword_sentiment。"""
    if date_key not in judged.columns:
        raise ValueError(f"date_key={date_key!r} not in judged columns")

    df = judged.copy()
    df["trade_date"] = pd.to_datetime(df[date_key], errors="coerce").dt.normalize()
    df = df.dropna(subset=["trade_date", "code"])
    if df.empty:
        return pd.DataFrame(
            columns=[
                "code",
                "trade_date",
                "kw_news_count",
                "kw_sent_pos",
                "kw_sent_neg",
                "kw_sent_neu",
                "kw_sentiment_score",
                "kw_sentiment_dom",
            ]
        )

    df["sentiment_num"] = df["keyword_sentiment"].map(SENTIMENT_NUM).fillna(0).astype(int)
    df["is_pos"] = (df["keyword_sentiment"] == "positive").astype(int)
    df["is_neg"] = (df["keyword_sentiment"] == "negative").astype(int)
    df["is_neu"] = (df["keyword_sentiment"] == "neutral").astype(int)

    if "publish_time" in df.columns:
        df["_sort_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    else:
        df["_sort_time"] = df["trade_date"]

    agg = (
        df.groupby(["code", "trade_date"], as_index=False)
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

    last_idx = df.sort_values("_sort_time").groupby(["code", "trade_date"], sort=False).tail(1)
    last = last_idx[["code", "trade_date", "keyword_sentiment"]].rename(
        columns={"keyword_sentiment": "kw_sentiment_last"}
    )
    agg = agg.merge(last, on=["code", "trade_date"], how="left")
    agg["kw_has_news"] = 1
    return agg


def _normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    if "代码" not in chunk.columns:
        return pd.DataFrame()
    if "时间" in chunk.columns:
        chunk["时间"] = pd.to_datetime(chunk["时间"], errors="coerce")
    elif "dt" in chunk.columns:
        chunk["时间"] = pd.to_datetime(chunk["dt"], errors="coerce")
    else:
        return pd.DataFrame()
    chunk = chunk.dropna(subset=["时间"])
    chunk["代码"] = chunk["代码"].astype(str)
    for col in _NUM_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
    keep = [c for c in PANEL_COLS if c in chunk.columns]
    return chunk[keep]


def load_market_panel(
    universe_path: Path,
    *,
    codes: set[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """从股票日频 panel CSV 分块读取（jq 或 iFinD 列格式兼容）。"""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    code_set = {str(c) for c in codes}
    chunks: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        universe_path,
        usecols=lambda c: c in _READ_COLS,
        chunksize=500_000,
        low_memory=False,
    ):
        chunk = _normalize_chunk(chunk)
        if chunk.empty:
            continue
        td = chunk["时间"].dt.normalize()
        chunk = chunk[(td >= start) & (td <= end)]
        chunk = chunk[chunk["代码"].isin(code_set)]
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        return pd.DataFrame(columns=PANEL_COLS + ["trade_date"])

    out = pd.concat(chunks, ignore_index=True)
    out = out.sort_values(["代码", "时间"]).drop_duplicates(["代码", "时间"], keep="last")
    out["trade_date"] = out["时间"].dt.normalize()
    return out


def attach_sentiment(
    market: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Left join：保留行情每一行，附加情感特征。"""
    feat = features.rename(columns={"code": "代码"})
    merged = market.merge(feat, on=["代码", "trade_date"], how="left")
    merged["kw_has_news"] = merged["kw_has_news"].fillna(0).astype(int)
    for col in ("kw_news_count", "kw_sent_pos", "kw_sent_neg", "kw_sent_neu"):
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(int)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach keyword_sentiment to daily stock panel (getMktEqud).")
    ap.add_argument("--judged-csv", type=Path, default=JUDGED_CSV)
    ap.add_argument("--universe-csv", type=Path, default=UNIVERSE_CSV, help="getMktEqud 日行情 CSV")
    ap.add_argument(
        "--market",
        type=Path,
        default=None,
        help="已弃用，等同 --universe-csv（保留兼容）",
    )
    ap.add_argument(
        "--date-key",
        choices=("publish_date", "next_trade_date", "analysis_anchor_date"),
        default="analysis_anchor_date",
        help="情感特征对齐日期：analysis_anchor_date=决策窗口日（默认）；publish_date=发布日；next_trade_date=首个交易日",
    )
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--news-only", action="store_true", help="只输出有新闻情感特征的行")
    args = ap.parse_args()

    universe_path = args.market if args.market is not None else args.universe_csv

    judged = pd.read_csv(args.judged_csv, low_memory=False)
    if "keyword_sentiment" not in judged.columns:
        raise SystemExit("judged CSV 缺少 keyword_sentiment 列，请先跑 judge 步骤")

    features = aggregate_sentiment(judged, date_key=args.date_key)
    if features.empty:
        raise SystemExit("无有效情感特征可聚合")

    codes = set(features["code"].astype(str).unique())
    start = features["trade_date"].min()
    end = features["trade_date"].max()

    print(f"--- 情感特征: {len(features)} 个 (code, date) ---")
    print(f"    日期范围: {start.date()} ~ {end.date()}, 股票数: {len(codes)}")
    print(f"    date_key={args.date_key}")
    print(f"    行情源: {universe_path}")

    market = load_market_panel(universe_path, codes=codes, start=start, end=end)
    if market.empty:
        raise SystemExit(f"行情 panel 为空，请检查 {universe_path}")
    print(
        f"--- 行情面板: {len(market)} 行, "
        f"日期 {market['trade_date'].min().date()} ~ {market['trade_date'].max().date()} ---"
    )

    out = attach_sentiment(market, features)
    if args.news_only:
        out = out[out["kw_has_news"] == 1].copy()

    matched = int(out["kw_has_news"].sum())
    print(f"--- 关联结果: {len(out)} 行, 有新闻特征 {matched} 行 ({100 * matched / max(len(out), 1):.1f}%) ---")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Wrote -> {args.output}")


if __name__ == "__main__":
    main()
