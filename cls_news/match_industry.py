#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""行业政策新闻 → 同花顺全球行业板块（非个股）。

输出粒度：新闻 × 行业；next_day_pct 为行业内个股等权平均涨跌幅。
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import jieba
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
from cls_news.paths import ANALYSIS_TIME_BUCKETS, CLASSIFIED_CSV, MATCHED_INDUSTRY_CSV, PIPELINE_START_DATE, RAW_DIR, STOCK_MB_CSV, UNIVERSE_CSV  # noqa: E402
from cls_news.returns_panel import build_return_panels, load_trading_calendar  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
jieba.setLogLevel(logging.WARNING)

# 同花顺全球行业（11 类）+ 常见别名 → 标准行业名
INDUSTRY_NAMES: tuple[str, ...] = (
    "信息技术",
    "公用事业",
    "医疗保健",
    "原材料",
    "工业",
    "房地产",
    "日常消费品",
    "能源",
    "通讯业务",
    "金融",
    "非日常生活消费品",
)

INDUSTRY_ALIASES: dict[str, str] = {
    "半导体": "信息技术",
    "芯片": "信息技术",
    "软件": "信息技术",
    "人工智能": "信息技术",
    "算力": "信息技术",
    "通信": "通讯业务",
    "电信": "通讯业务",
    "5G": "通讯业务",
    "券商": "金融",
    "银行": "金融",
    "保险": "金融",
    "证券": "金融",
    "医药": "医疗保健",
    "创新药": "医疗保健",
    "医疗器械": "医疗保健",
    "光伏": "能源",
    "锂电": "原材料",
    "煤炭": "能源",
    "钢铁": "原材料",
    "有色": "原材料",
    "房地产": "房地产",
    "地产": "房地产",
    "汽车": "非日常生活消费品",
    "新能源车": "非日常生活消费品",
    "消费": "日常消费品",
    "白酒": "日常消费品",
    "电力": "公用事业",
    "军工": "工业",
    "机械": "工业",
    "化工": "原材料",
}


def build_industry_index(
    mb_csv: Path,
    *,
    max_terms_per_industry: int = 80,
) -> Tuple[Dict[str, List[str]], Dict[str, float]]:
    """行业倒排：词条 -> 行业；IDF 按覆盖行业数。"""
    df = pd.read_csv(mb_csv)
    inverted: Dict[str, set[str]] = defaultdict(set)

    def add(term: str, industry: str) -> None:
        term = term.strip()
        if len(term) >= 2 and industry:
            inverted[term].add(industry)

    for name in INDUSTRY_NAMES:
        add(name, name)
        jieba.add_word(name, freq=2_000_000)

    for alias, industry in INDUSTRY_ALIASES.items():
        add(alias, industry)
        jieba.add_word(alias, freq=1_000_000)

    # 每个行业取高频产品/业务短语（来自成分股）
    _split = re.compile(r"[、，,；;。.／/\s（）()【】\[\]：:]+")
    per_ind: Dict[str, set[str]] = defaultdict(set)
    for _, row in df.iterrows():
        industry = _clean(row.get("所属同花顺全球行业"))
        if industry not in INDUSTRY_NAMES:
            continue
        for col in ("主营产品名称", "主营业务"):
            text = _clean(row.get(col))
            for seg in _split.split(text):
                seg = seg.strip()
                if 2 <= len(seg) <= 8 and seg not in INDUSTRY_NAMES:
                    per_ind[industry].add(seg)
    for industry, terms in per_ind.items():
        for term in sorted(terms)[:max_terms_per_industry]:
            add(term, industry)
            jieba.add_word(term, freq=500_000)

    n = max(1, len(INDUSTRY_NAMES))
    idf = {term: math.log(n / len(industries)) + 1.0 for term, industries in inverted.items()}
    posting = {term: list(industries) for term, industries in inverted.items()}
    logger.info("行业索引：词条 %d，行业 %d", len(posting), len(INDUSTRY_NAMES))
    return posting, idf


def match_industries(text: str, inverted: Dict[str, List[str]], idf: Dict[str, float]) -> Dict[str, dict]:
    if not text:
        return {}
    tokens = {t.strip() for t in jieba.lcut(text) if len(t.strip()) >= 2 and t.strip() in inverted}
    scores: Dict[str, dict] = {}
    for term in tokens:
        w = idf.get(term, 1.0)
        weight = 3.0 if term in INDUSTRY_NAMES else (2.0 if term in INDUSTRY_ALIASES else 1.0)
        for industry in inverted[term]:
            s = scores.setdefault(industry, {"score": 0.0, "terms": set()})
            s["score"] += weight * w
            s["terms"].add(term)
    return scores


def process(
    files: List[Path],
    inverted: Dict[str, List[str]],
    idf: Dict[str, float],
    returns,
    *,
    top_k: int,
    min_score: float,
    min_terms: int,
    news_class: Dict[int, Tuple[str, str, str]] | None,
    start_date: str | None,
    end_date: str | None,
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
            text = (_clean(r.get("title")) + "\n" + _clean(r.get("content"))).strip()
            scores = match_industries(text, inverted, idf)
            if not scores:
                continue
            ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
            kept = 0
            news_dt = pd.to_datetime(r.get("publish_date"), errors="coerce")
            for industry, s in ranked:
                if kept >= top_k:
                    break
                if s["score"] < min_score or len(s["terms"]) < min_terms:
                    continue
                next_pct, next_date = float("nan"), pd.NaT
                if pd.notna(news_dt):
                    next_pct, next_date = returns.return_for_bucket(
                        industry, news_dt.normalize(), bucket_val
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
                    "title": _clean(r.get("title")),
                    "content": _clean(r.get("content")),
                    "industry": industry,
                    "next_trade_date": "" if pd.isna(next_date) else pd.Timestamp(next_date).strftime("%Y-%m-%d"),
                    "next_day_pct": "" if pd.isna(next_pct) else round(next_pct, 4),
                    "score": round(s["score"], 3),
                    "n_terms": len(s["terms"]),
                    "match_terms": "|".join(sorted(s["terms"])),
                })
                kept += 1
            if kept:
                n_news += 1
        logger.info("%s：命中行业新闻 %d 条", fp.name, n_news)

    cols = [
        "news_id", "publish_date", "publish_time", "scope", "event_type", "time_bucket",
        "analysis_anchor_date",
        "title", "content", "industry", "next_trade_date", "next_day_pct",
        "score", "n_terms", "match_terms",
    ]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    p = argparse.ArgumentParser(description="行业政策新闻 → 行业板块（非个股）")
    p.add_argument("--cls-dir", default=str(RAW_DIR))
    p.add_argument("--cls-file", default=None)
    p.add_argument("--classified-csv", default=str(CLASSIFIED_CSV))
    p.add_argument("--scope", default="行业政策")
    p.add_argument("--mb-csv", default=str(STOCK_MB_CSV))
    p.add_argument("--universe-csv", default=str(UNIVERSE_CSV))
    p.add_argument("--out", default=str(MATCHED_INDUSTRY_CSV))
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--min-score", type=float, default=2.0)
    p.add_argument("--min-terms", type=int, default=1)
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

    inverted, idf = build_industry_index(Path(args.mb_csv))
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

    industry_panel, _ = build_return_panels(args.universe_csv, args.mb_csv, lo, hi)
    trading_dates = load_trading_calendar(args.universe_csv, lo, hi)
    out_df = process(
        files, inverted, idf, industry_panel,
        top_k=args.top_k, min_score=args.min_score, min_terms=args.min_terms,
        news_class=news_class, start_date=args.start_date, end_date=args.end_date,
        time_buckets=time_buckets,
        trading_dates=trading_dates,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("完成：%d 行「新闻×行业」，写入 %s", len(out_df), out_path)


if __name__ == "__main__":
    main()
