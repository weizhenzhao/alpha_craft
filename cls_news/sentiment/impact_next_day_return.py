#!/usr/bin/env python3
"""Match cls_stock_analysis_vllm_async predictions to next trading day return from iFinD_stock_tol.csv.

Loads *_stocks.csv rows with impact in {positive, negative} and confidence strictly above --min-confidence (default 0.8).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PKG = Path(__file__).resolve().parent.parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.paths import KEYWORD_OUTPUT, MARKET_CSV, PROJECT_ROOT  # noqa: E402
from news_merge_with_returns import NewsReturnsMerger  # noqa: E402

_ROOT = PROJECT_ROOT


def load_predictions(
    cls_dir: str,
    *,
    min_confidence: float = 0.8,
    score_as_confidence: bool = False,
    impact_from_return: bool = False,
) -> pd.DataFrame:
    """加载新闻-股票关联数据。

    支持：
    - cls_stock_analysis_vllm_async/*_stocks.csv (LLM分析，含 impact, confidence)
    - data/cls_news_main_business.csv (主营业务匹配，无 impact/confidence，有 score, next_day_pct)
    """
    p = Path(cls_dir)
    if p.is_file():
        paths = [str(p)]
    else:
        paths = sorted(glob.glob(os.path.join(cls_dir, "*_stocks.csv")))
        if not paths:
            paths = sorted(glob.glob(os.path.join(cls_dir, "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No CSV found under {cls_dir}")

    # 基础列：个股(code) / 行业(industry) / 宏观(index_id) 三选一
    text_cols = {"publish_date", "title", "content"}
    parts = []
    for p in paths:
        df_part = pd.read_csv(p, low_memory=False)

        if "news_id" not in df_part.columns and "id" in df_part.columns:
            df_part = df_part.rename(columns={"id": "news_id"})

        miss = text_cols - set(df_part.columns)
        if miss:
            raise ValueError(f"{p} missing columns: {sorted(miss)}")

        if "code" not in df_part.columns:
            if "industry" in df_part.columns:
                df_part["code"] = df_part["industry"].astype(str)
            elif "index_id" in df_part.columns:
                df_part["code"] = df_part["index_id"].astype(str)
            else:
                raise ValueError(f"{p} missing entity column: code / industry / index_id")

        # 名字列
        if "name" in df_part.columns:
            df_part["stock_name"] = df_part["name"].fillna("").astype(str).str.strip()
            df_part = df_part.drop(columns=["name"])
        elif "股票简称" in df_part.columns:
            df_part["stock_name"] = df_part["股票简称"].fillna("").astype(str).str.strip()
        else:
            df_part["stock_name"] = ""

        # LLM 格式: 有 impact 和 confidence
        # 主营业务匹配格式: 无 impact/confidence，有 score 和 next_day_pct
        has_llm_cols = "impact" in df_part.columns and "confidence" in df_part.columns
        has_match_cols = "score" in df_part.columns

        if has_llm_cols:
            # 标准 LLM 格式
            conf = pd.to_numeric(df_part["confidence"], errors="coerce")
            n_before = len(df_part)
            df_part = df_part[conf > min_confidence]
            print(f"--- confidence filter (>{min_confidence}): {n_before} -> {len(df_part)} rows ---")
            df_part = df_part[df_part["impact"].isin(["positive", "negative"])]
        elif has_match_cols and score_as_confidence:
            # 主营业务匹配格式：用 score 当 confidence，用 next_day_pct 符号当 impact
            conf = pd.to_numeric(df_part["score"], errors="coerce")
            n_before = len(df_part)
            df_part = df_part[conf > min_confidence]
            print(f"--- score filter (>{min_confidence}): {n_before} -> {len(df_part)} rows ---")

            # 如果没有 impact，用 next_day_pct 的符号生成（或标记为 unknown）
            if impact_from_return and "next_day_pct" in df_part.columns:
                ret = pd.to_numeric(df_part["next_day_pct"], errors="coerce")
                df_part["impact"] = ret.apply(lambda x: "positive" if pd.notna(x) and x > 0 else ("negative" if pd.notna(x) and x < 0 else "neutral"))
            else:
                df_part["impact"] = "unknown"
        else:
            print(f"--- {p}: 保留所有行 (无 confidence/score 过滤) ---")
            if "impact" not in df_part.columns:
                df_part["impact"] = "unknown"

        parts.append(df_part)

    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["code"])
    if "impact" not in df.columns:
        df["impact"] = "unknown"
    df["publish_date"] = pd.to_datetime(df["publish_date"]).dt.normalize()
    t = df["title"].fillna("").astype(str).str.strip()
    c = df["content"].fillna("").astype(str).str.strip()
    df["full_content"] = (t + "\n" + c).str.strip()
    return df


def load_market_subset(
    market_path: str,
    min_date: pd.Timestamp,
    codes: set[str],
) -> pd.DataFrame:
    usecols = ["代码", "时间", "涨跌幅(%)"]
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        market_path,
        usecols=usecols,
        chunksize=400_000,
        low_memory=False,
    ):
        chunk["时间"] = pd.to_datetime(chunk["时间"], errors="coerce")
        chunk = chunk.dropna(subset=["时间"])
        chunk = chunk[chunk["时间"] >= min_date]
        chunk = chunk[chunk["代码"].isin(codes)]
        if len(chunk):
            chunk["涨跌幅(%)"] = pd.to_numeric(chunk["涨跌幅(%)"], errors="coerce")
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    out = pd.concat(chunks, ignore_index=True)
    out = out.sort_values(["代码", "时间"]).drop_duplicates(["代码", "时间"], keep="last")
    return out


def map_next_trading_metrics(pred: pd.DataFrame, mkt: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """For each row: 涨跌幅(%) and calendar date of the first trading day strictly after publish_date."""
    if mkt.empty:
        na_pct = pd.Series(np.nan, index=pred.index, dtype=np.float64)
        na_dt = pd.Series(pd.NaT, index=pred.index, dtype="datetime64[ns]")
        return na_pct, na_dt

    by_code: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, g in mkt.groupby("代码", sort=False):
        d = g["时间"].values.astype("datetime64[D]")
        o = np.argsort(d, kind="mergesort")
        d_sorted = d[o]
        p_sorted = g["涨跌幅(%)"].values[o]
        by_code[code] = (d_sorted, p_sorted)

    result_pct = pd.Series(np.nan, index=pred.index, dtype=np.float64)
    result_date = pd.Series(pd.NaT, index=pred.index, dtype="datetime64[ns]")
    for code, sub in pred.groupby("code", sort=False):
        if code not in by_code:
            continue
        dates_m, pcts_m = by_code[code]
        pub = sub["publish_date"].values.astype("datetime64[D]")
        pos = np.searchsorted(dates_m, pub, side="right")
        ok = pos < len(dates_m)
        idx_ok = sub.index[ok]
        p_ok = pos[ok]
        result_pct.loc[idx_ok] = pcts_m[p_ok]
        result_date.loc[idx_ok] = pd.to_datetime(dates_m[p_ok])
    return result_pct, result_date


def build_keyword_analysis_frame(pred: pd.DataFrame) -> pd.DataFrame:
    """Align column names with NewsReturnsMerger.analyze_keywords_returns expectations.

    ``direction`` is the VLLM ``impact`` label (positive / negative), not price up/down.
    Keeps time_bucket and event_type if present for downstream grouping.
    """
    valid = pred["next_day_pct"].notna() & pred["full_content"].astype(str).str.len().gt(0)
    sub = pred.loc[valid].copy()
    sub["next_day_return"] = sub["next_day_pct"]
    if "code" in sub.columns:
        entity = sub["code"]
    elif "industry" in sub.columns:
        entity = sub["industry"]
    elif "index_id" in sub.columns:
        entity = sub["index_id"]
    else:
        entity = "unknown"
    sub["stock_code"] = entity.astype(str)
    sub["stock_code_norm"] = entity.astype(str)
    sub["direction"] = (
        sub["impact"].map(
            lambda x: str(x).strip().lower() if pd.notna(x) and str(x).strip() else "unknown"
        )
        if "impact" in sub.columns
        else "unknown"
    )
    sub["news_count"] = 1
    if "next_trade_date" in sub.columns:
        sub["next_date"] = pd.to_datetime(sub["next_trade_date"]).dt.normalize()
    else:
        sub["next_date"] = pd.NaT
    # 保留时段和事件类型用于后续分析
    if "time_bucket" in sub.columns:
        sub["time_bucket"] = sub["time_bucket"].astype(str)
    if "event_type" in sub.columns:
        sub["event_type"] = sub["event_type"].astype(str)
    return sub


def run_keyword_analysis(
    pred: pd.DataFrame,
    *,
    top_vocab: int,
    save_samples: int,
    output_csv: str,
    max_rows: int | None,
    keyword_min_count: int,
) -> None:
    base = build_keyword_analysis_frame(pred)
    if base.empty:
        print("--- keyword vs next-day return: no rows with return + non-empty text ---")
        return
    if max_rows is not None and len(base) > max_rows:
        base = base.sample(n=max_rows, random_state=42)
        print(f"--- keyword analysis: subsampled to {max_rows} rows ---")

    # 保存原始索引用于后续合并额外列
    base = base.reset_index(drop=True)
    extra_cols = []
    if "time_bucket" in base.columns:
        extra_cols.append("time_bucket")
    if "event_type" in base.columns:
        extra_cols.append("event_type")

    merger = NewsReturnsMerger(
        news_dir=str(_ROOT / "news_csv"),
        market_data_path=str(MARKET_CSV),
        output_path=str(_ROOT / "news_with_returns.csv"),
    )
    keyword_df, sample_df = merger.analyze_keywords_returns(
        base,
        top_n=top_vocab,
        save_samples=save_samples,
    )
    if keyword_df.empty:
        print("--- keyword analysis: no keyword_df produced ---")
        return

    # 把 time_bucket 和 event_type 合并到 sample_df
    if extra_cols and not sample_df.empty:
        # analyze_keywords_returns 按 base 的顺序取前 save_samples 条
        extra_data = base.loc[: len(sample_df) - 1, extra_cols].reset_index(drop=True)
        sample_df = pd.concat([sample_df.reset_index(drop=True), extra_data], axis=1)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    merger.save_keyword_analysis(
        keyword_df, sample_df, output_csv, min_count=keyword_min_count
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cls-dir",
        default=str(_ROOT / "news_out" / "cls_stock_analysis_vllm_async"),
        help="Directory with *_stocks.csv (or single CSV file path).",
    )
    ap.add_argument(
        "--input-csv",
        default=None,
        help="Direct input CSV path (e.g., data/cls_news_main_business.csv), overrides --cls-dir",
    )
    ap.add_argument(
        "--market",
        default=str(MARKET_CSV),
        help="iFinD daily quotes CSV (used if input lacks 'next_day_pct').",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=0.8,
        help="只保留 confidence/score 严格大于该值的行（默认 0.8）。",
    )
    ap.add_argument(
        "--score-as-confidence",
        action="store_true",
        help="对无 confidence 列的文件，用 'score' 列替代进行过滤（用于主营业务匹配结果）",
    )
    ap.add_argument(
        "--impact-from-return",
        action="store_true",
        help="对无 impact 列的文件，用 next_day_pct 符号生成 impact（正=positive, 负=negative）",
    )
    ap.add_argument(
        "--analyze-keywords",
        action="store_true",
        help="Extract jieba TF-IDF keywords from title+content and relate to next-day return (see news_merge_with_returns.py).",
    )
    ap.add_argument(
        "--keyword-output",
        default=str(KEYWORD_OUTPUT),
        help="Base path for keyword CSV outputs (samples / by_return use sibling names).",
    )
    ap.add_argument(
        "--keyword-vocab-top",
        type=int,
        default=50_000,
        help="Keep up to this many highest-frequency keywords in the raw export; ranking uses --keyword-min-count.",
    )
    ap.add_argument(
        "--keyword-samples",
        type=int,
        default=100,
        help="Number of sample rows with keyword previews to save.",
    )
    ap.add_argument(
        "--keyword-max-rows",
        type=int,
        default=None,
        help="If set, randomly sample this many matched rows before keyword extraction (faster tests).",
    )
    ap.add_argument(
        "--keyword-min-count",
        type=int,
        default=100,
        help="Keywords must appear at least this many times to enter ranking and *_by_return.csv (default 100).",
    )
    args = ap.parse_args()

    # 优先使用 --input-csv
    input_path = os.path.abspath(args.input_csv) if args.input_csv else os.path.abspath(args.cls_dir)
    market_path = os.path.abspath(args.market)

    pred = load_predictions(
        input_path,
        min_confidence=args.min_confidence,
        score_as_confidence=args.score_as_confidence,
        impact_from_return=args.impact_from_return,
    )

    # 如果输入已有 next_day_pct，直接使用；否则从行情关联
    if "next_day_pct" in pred.columns:
        print("--- using existing 'next_day_pct' from input ---")
        matched = pd.to_numeric(pred["next_day_pct"], errors="coerce").notna()
    else:
        min_mkt = pred["publish_date"].min() - pd.Timedelta(days=1)
        codes = set(pred["code"].astype(str).unique())
        mkt = load_market_subset(market_path, min_mkt, codes)
        pred["next_day_pct"], pred["next_trade_date"] = map_next_trading_metrics(pred, mkt)
        pred["next_trade_date"] = pd.to_datetime(pred["next_trade_date"]).dt.normalize()
        matched = pred["next_day_pct"].notna()

    # LLM impact 对比统计（主营业务匹配无 impact 时跳过）
    if "impact" in pred.columns and pred["impact"].isin(["positive", "negative"]).any():
        valid_impact = pred["impact"].isin(["positive", "negative"])
        pos = pred[(pred["impact"] == "positive") & matched & valid_impact]["next_day_pct"]
        neg = pred[(pred["impact"] == "negative") & matched & valid_impact]["next_day_pct"]

        print("--- cls_impact vs next trading day return ---")
        print(f"predictions (positive+negative): {len(pred)}")
        print(f"matched next-day return: {matched.sum()} ({100 * matched.mean():.2f}%)")
        if len(pos) > 0:
            print(f"positive n={len(pos)} mean={pos.mean():.4f}% median={pos.median():.4f}%")
        if len(neg) > 0:
            print(f"negative n={len(neg)} mean={neg.mean():.4f}% median={neg.median():.4f}%")
        if len(pos) > 0 and len(neg) > 0:
            print(f"difference (pos - neg) mean: {(pos.mean() - neg.mean()):.4f}%")
    else:
        print("--- skip impact vs return stats (input has no LLM impact labels) ---")
        print(f"rows: {len(pred)}, matched next-day return: {matched.sum()} ({100 * matched.mean():.2f}%)")

    if args.analyze_keywords:
        run_keyword_analysis(
            pred,
            top_vocab=args.keyword_vocab_top,
            save_samples=args.keyword_samples,
            output_csv=os.path.abspath(args.keyword_output),
            max_rows=args.keyword_max_rows,
            keyword_min_count=args.keyword_min_count,
        )


if __name__ == "__main__":
    main()
