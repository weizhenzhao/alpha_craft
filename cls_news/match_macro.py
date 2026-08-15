#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""宏观海外新闻 → 中证800（000906.SH）。

每条宏观新闻对齐中证800；next_day_pct 来自官方指数涨跌幅 Excel。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

_PKG = Path(__file__).resolve().parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.classify import analysis_anchor_date as calc_analysis_anchor_date
from cls_news.classify import parse_time_buckets_arg, time_bucket as news_time_bucket
from cls_news.match_main_business import (  # noqa: E402
    _clean,
    load_news_class,
)
from cls_news.news_files import filter_cls_files_by_date, files_date_range as _files_date_range, iter_cls_files  # noqa: E402
from cls_news.paths import (  # noqa: E402
    ANALYSIS_TIME_BUCKETS,
    CLASSIFIED_CSV,
    MACRO_INDEX_XLSX,
    MATCHED_MACRO_CSV,
    PIPELINE_START_DATE,
    RAW_DIR,
)
from cls_news.returns_panel import (  # noqa: E402
    DEFAULT_MACRO_INDEX,
    detect_macro_index,
    load_macro_index_panel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def process(
    files: List[Path],
    index_returns,
    *,
    news_class: Dict[int, Tuple[str, str, str]] | None,
    start_date: str | None,
    end_date: str | None,
    force_index: str | None = None,
    time_buckets: frozenset[str] | None = ANALYSIS_TIME_BUCKETS,
    trading_dates=None,
) -> pd.DataFrame:
    rows: list[dict] = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
        except Exception as e:  # noqa: BLE001
            logger.warning("跳过 %s：%s", fp.name, e)
            continue
        if "id" not in df.columns:
            continue
        if start_date or end_date:
            pd_dt = pd.to_datetime(df.get("publish_date"), errors="coerce")
            if start_date:
                df = df.loc[pd_dt >= pd.Timestamp(start_date)]
            if end_date:
                df = df.loc[pd_dt <= pd.Timestamp(end_date)]
        n_news = 0
        for _, r in df.iterrows():
            scope_val, event_val, bucket_val = "", "", ""
            if news_class is not None:
                try:
                    nid = int(r.get("id"))
                except (TypeError, ValueError):
                    continue
                if nid not in news_class:
                    continue
                scope_val, event_val, bucket_val = news_class[nid]
            if time_buckets is not None:
                pub_time = _clean(r.get("publish_time"))
                tb = bucket_val or news_time_bucket(pub_time)
                if tb not in time_buckets:
                    continue
                bucket_val = tb
            title = _clean(r.get("title"))
            content = _clean(r.get("content"))
            text = (title + "\n" + content).strip()
            if force_index:
                idx_id = force_index
                idx_name = force_index
                matched = []
            else:
                idx_id, idx_name, matched = detect_macro_index(text)
            news_dt = pd.to_datetime(r.get("publish_date"), errors="coerce")
            next_pct, next_date = float("nan"), pd.NaT
            if pd.notna(news_dt):
                next_pct, next_date = index_returns.return_for_bucket(
                    idx_id, news_dt.normalize(), bucket_val
                )
            anchor = calc_analysis_anchor_date(
                news_dt.normalize() if pd.notna(news_dt) else pd.NaT,
                bucket_val,
                trading_dates,
            )
            rows.append({
                "news_id": r.get("id"),
                "publish_date": _clean(r.get("publish_date")),
                "publish_time": _clean(r.get("publish_time")),
                "scope": scope_val,
                "event_type": event_val,
                "time_bucket": bucket_val,
                "analysis_anchor_date": "" if pd.isna(anchor) else anchor.strftime("%Y-%m-%d"),
                "title": title,
                "content": content,
                "index_id": idx_id,
                "index_name": idx_name,
                "next_trade_date": "" if pd.isna(next_date) else pd.Timestamp(next_date).strftime("%Y-%m-%d"),
                "next_day_pct": "" if pd.isna(next_pct) else round(next_pct, 4),
                "match_terms": "|".join(matched),
            })
            n_news += 1
        logger.info("%s：宏观新闻 %d 条", fp.name, n_news)

    cols = [
        "news_id", "publish_date", "publish_time", "scope", "event_type", "time_bucket",
        "analysis_anchor_date",
        "title", "content", "index_id", "index_name", "next_trade_date", "next_day_pct",
        "match_terms",
    ]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    p = argparse.ArgumentParser(description="宏观海外新闻 → 中证800（000906.SH）")
    p.add_argument("--cls-dir", default=str(RAW_DIR))
    p.add_argument("--cls-file", default=None)
    p.add_argument("--classified-csv", default=str(CLASSIFIED_CSV))
    p.add_argument("--scope", default="宏观海外")
    p.add_argument("--index-xlsx", default=str(MACRO_INDEX_XLSX), help="中证800历史价格 Excel")
    p.add_argument("--out", default=str(MATCHED_MACRO_CSV))
    p.add_argument(
        "--force-index",
        default=None,
        help=f"强制所有新闻对齐指定指数 id（默认 {DEFAULT_MACRO_INDEX}）",
    )
    p.add_argument("--start-date", default=PIPELINE_START_DATE)
    p.add_argument("--end-date", default=None)
    p.add_argument(
        "--time-buckets",
        default="analysis",
        help="保留的 time_bucket；analysis=尾盘+盘后（默认），all=全部时段",
    )
    p.add_argument("--all-time-buckets", action="store_true", help="纳入全部时段")
    args = p.parse_args()

    time_buckets = None if args.all_time_buckets else parse_time_buckets_arg(args.time_buckets)

    files = filter_cls_files_by_date(
        iter_cls_files(Path(args.cls_dir), Path(args.cls_file) if args.cls_file else None),
        args.start_date,
        args.end_date,
    )
    if not files:
        raise SystemExit("未找到 cls 新闻文件")

    news_class = load_news_class(
        Path(args.classified_csv),
        [s.strip() for s in args.scope.split(",") if s.strip()],
        time_buckets=time_buckets,
    )
    lo, hi = _files_date_range(files)
    if args.start_date:
        lo = pd.Timestamp(args.start_date) if lo is None else min(lo, pd.Timestamp(args.start_date))
    if args.end_date:
        hi = pd.Timestamp(args.end_date) if hi is None else max(hi, pd.Timestamp(args.end_date))
    if lo is None or hi is None:
        lo, hi = pd.Timestamp("2000-01-01"), pd.Timestamp.today().normalize()

    index_panel = load_macro_index_panel(args.index_xlsx, lo, hi)
    idx_key = args.force_index or DEFAULT_MACRO_INDEX
    ser = index_panel._series.get(idx_key)
    trading_dates = ser[0] if ser is not None else None
    out_df = process(
        files, index_panel,
        news_class=news_class,
        start_date=args.start_date,
        end_date=args.end_date,
        force_index=args.force_index,
        time_buckets=time_buckets,
        trading_dates=trading_dates,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("完成：%d 行「新闻×中证800」，写入 %s", len(out_df), out_path)


if __name__ == "__main__":
    main()
