#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用「倒排索引 + jieba」把财联社新闻关联到股票主营业务（不使用 Aho-Corasick）。

思路（方案 3 的索引版）：
  1) 离线：从 data/stock_main_business.csv 拆出每只股票的「业务词 / 产品词 / 行业词 / 简称」，
     建一张倒排表  词 -> [(股票代码, 字段, 权重)]，并把这些词加入 jieba 自定义词典。
  2) 在线：对每条新闻 title+content 用 jieba 切词；因为词典里已含主营业务短语，
     像「湿电子化学品」「企业级SSD」这类长短语也能被整体切出，再去倒排表里查。
  3) 打分：同一只股票命中的词越多、词越独特（IDF 越高）、命中字段权重越高，得分越高。
     每条新闻取 Top-K 且不低于 min-score 的股票输出。

不调用大模型，不引入 Aho-Corasick，仅依赖 pandas + jieba。

示例：
  # 跑全部 cls_csv，输出到 data/cls_news_main_business.csv
  python3 cls_match_main_business.py

  # 只跑某个日期范围
  python3 cls_match_main_business.py --start-date 2026-05-01 --end-date 2026-05-23

  # 跑单个文件、调高阈值、每条新闻最多 3 只股票
  python3 cls_match_main_business.py --cls-file cls_csv/cls_telegraph_2026-05-22.csv --top-k 3 --min-score 4

  # 第2步：用它过滤出个股新闻，再关联股票
  python3 cls_match_main_business.py --classified-csv data/cls_news_classified.csv --scope 个股 --min-terms 2 --min-score 50
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import jieba

import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.classify import analysis_anchor_date as calc_analysis_anchor_date
from cls_news.classify import parse_time_buckets_arg, time_bucket as news_time_bucket
from cls_news.news_files import filter_cls_files_by_date, files_date_range as _files_date_range, iter_cls_files
from cls_news.paths import ANALYSIS_TIME_BUCKETS, CLASSIFIED_CSV, MATCHED_CSV, PIPELINE_START_DATE, RAW_DIR, STOCK_MB_CSV, UNIVERSE_CSV
from cls_news.returns_panel import load_trading_calendar

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
jieba.setLogLevel(logging.WARNING)

_ROOT = _PKG

# ── 字段权重：命中「简称」最强，其次产品、业务，行业最弱 ──────────────────
FIELD_WEIGHT = {
    "name": 5.0,       # 股票简称
    "product": 3.0,    # 主营产品名称
    "business": 2.0,   # 主营业务
    "industry": 0.6,   # 所属同花顺全球行业
}

# ── 泛词黑名单：出现即跳过，避免「业务/服务/科技」扫出半个市场 ──────────────
TERM_BLACKLIST = {
    "业务", "服务", "公司", "产品", "经营", "销售", "生产", "研发", "制造",
    "及其", "以及", "相关", "其他", "其它", "等", "为主", "主要", "提供",
    "科技", "技术", "发展", "产业", "系统", "设备", "解决方案", "项目",
    "管理", "投资", "运营", "建设", "开发", "加工", "贸易", "工程",
    "领域", "行业", "平台", "中心", "综合", "专业", "高新技术", "新型",
    "国家", "全球", "国内", "市场", "客户", "包括", "各种", "各类",
    "有限", "股份", "集团", "控股",
    # 高频且语义太泛、单独命中极易误报的词
    "智能", "商业", "融资", "贷款", "金融", "互联网", "数字", "信息",
    "材料", "新材料", "新能源", "智能化", "数字化", "智慧", "电子",
    "商品", "零售", "批发", "物流", "仓储", "租赁", "咨询",
}

# 按这些标点把「主营业务/产品」长句切成短语
_SPLIT_RE = re.compile(r"[、，,；;。.／/\s（）()【】\[\]：:“”\"'’‘]+")


def _clean(text: object) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    return str(text).strip()


def split_phrases(text: str) -> List[str]:
    """把主营业务/产品长句按标点拆成短语，保留 2~12 字、含中文的词。"""
    out: List[str] = []
    for seg in _SPLIT_RE.split(text):
        seg = seg.strip()
        if not seg:
            continue
        # 去掉纯数字/纯英文的碎片
        if not re.search(r"[\u4e00-\u9fff]", seg):
            continue
        if 2 <= len(seg) <= 12 and seg not in TERM_BLACKLIST:
            out.append(seg)
    return out


def build_index(
    mb_csv: Path,
    *,
    use_industry: bool = True,
    max_df_ratio: float = 0.3,
    breadth_power: float = 0.5,
) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, float], Dict[str, dict], Dict[str, float]]:
    """构建倒排索引。

    返回：
      inverted: 词 -> [(code, field), ...]
      idf:      词 -> idf 值
      meta:     code -> {股票简称, 所属同花顺全球行业, 主营业务, 主营产品名称, 词条数}
      breadth:  code -> 业务过宽惩罚系数（<=1，词条越多越小；breadth_power<=0 时全为 1）
    """
    df = pd.read_csv(mb_csv)
    need = {"代码", "股票简称", "主营业务", "主营产品名称", "所属同花顺全球行业"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"{mb_csv} 缺少列: {sorted(miss)}")

    # 词 -> {code: 最高字段权重对应的 field}
    term_postings: Dict[str, Dict[str, str]] = defaultdict(dict)
    meta: Dict[str, dict] = {}

    def add_term(term: str, code: str, field: str) -> None:
        if not term or term in TERM_BLACKLIST:
            return
        cur = term_postings[term].get(code)
        # 同一股票同一词，保留权重更高的字段
        if cur is None or FIELD_WEIGHT[field] > FIELD_WEIGHT[cur]:
            term_postings[term][code] = field

    for _, row in df.iterrows():
        code = _clean(row["代码"])
        if not code:
            continue
        name = _clean(row["股票简称"])
        industry = _clean(row["所属同花顺全球行业"])
        meta[code] = {
            "股票简称": name,
            "所属同花顺全球行业": industry,
            "主营业务": _clean(row["主营业务"]),
            "主营产品名称": _clean(row["主营产品名称"]),
        }

        # 简称：去掉 ST/* 等前缀噪音后作为最高权重词（长度>=2 才用，避免「PT」类）
        clean_name = re.sub(r"^[\*]*(ST|PT|N|C|U|W)?", "", name).strip()
        for nm in {name, clean_name}:
            if len(nm) >= 2 and re.search(r"[\u4e00-\u9fffA-Za-z]", nm):
                add_term(nm, code, "name")

        for term in split_phrases(_clean(row["主营产品名称"])):
            add_term(term, code, "product")
        for term in split_phrases(_clean(row["主营业务"])):
            add_term(term, code, "business")
        if use_industry and industry and industry not in TERM_BLACKLIST:
            add_term(industry, code, "industry")

    n_docs = max(1, len(meta))
    max_df = max(2, int(n_docs * max_df_ratio))

    inverted: Dict[str, List[Tuple[str, str]]] = {}
    idf: Dict[str, float] = {}
    dropped_df = 0
    # 统计每只股票贡献了多少个「业务/产品」词条（不含行业；用于业务过宽惩罚）
    code_term_count: Dict[str, int] = defaultdict(int)
    for term, postings in term_postings.items():
        df_count = len(postings)
        # 行业词允许覆盖很多股票（本就是粗粒度），其余词受 max_df 限制
        is_industry_only = all(f == "industry" for f in postings.values())
        if df_count > max_df and not is_industry_only:
            dropped_df += 1
            continue
        inverted[term] = [(code, field) for code, field in postings.items()]
        idf[term] = math.log(n_docs / df_count) + 1.0
        for code, field in postings.items():
            if field != "industry":
                code_term_count[code] += 1
        # 把词加入 jieba 词典，保证新闻中长短语能整体切出
        jieba.add_word(term, freq=2_000_000)

    # 业务过宽惩罚：以词条数中位数为基准，词条越多系数越小（长度归一化思想）
    counts = sorted(code_term_count.values())
    baseline = counts[len(counts) // 2] if counts else 1  # 中位数
    baseline = max(1, baseline)
    breadth: Dict[str, float] = {}
    for code in meta:
        n_terms_code = code_term_count.get(code, 0)
        meta[code]["词条数"] = n_terms_code
        if breadth_power <= 0 or n_terms_code <= baseline:
            breadth[code] = 1.0
        else:
            breadth[code] = (baseline / n_terms_code) ** breadth_power

    logger.info(
        "索引构建完成：股票 %d 只，有效词条 %d 个（按高频过滤剔除 %d 个，max_df=%d，"
        "业务词中位数=%d，惩罚指数=%.2f）",
        n_docs, len(inverted), dropped_df, max_df, baseline, breadth_power,
    )
    return inverted, idf, meta, breadth


def match_text(
    text: str,
    inverted: Dict[str, List[Tuple[str, str]]],
    idf: Dict[str, float],
    breadth: Dict[str, float] | None = None,
) -> Dict[str, dict]:
    """对单条新闻文本打分，返回 code -> {score, terms:set, fields:set}。"""
    if not text:
        return {}
    tokens = set()
    for tok in jieba.lcut(text):
        tok = tok.strip()
        if len(tok) >= 2 and tok in inverted:
            tokens.add(tok)

    scores: Dict[str, dict] = {}
    for term in tokens:
        w_idf = idf.get(term, 1.0)
        for code, field in inverted[term]:
            s = scores.setdefault(code, {"score": 0.0, "terms": set(), "fields": set()})
            s["score"] += FIELD_WEIGHT[field] * w_idf
            s["terms"].add(term)
            s["fields"].add(field)

    # 业务过宽惩罚：经营范围越广的公司整体降权（简称命中不参与，避免误伤精确点名）
    if breadth:
        for code, s in scores.items():
            if "name" not in s["fields"]:
                s["score"] *= breadth.get(code, 1.0)
    return scores


def load_news_class(
    classified_csv: Path,
    scopes: List[str],
    *,
    time_buckets: frozenset[str] | None = ANALYSIS_TIME_BUCKETS,
) -> Dict[int, Tuple[str, str, str]]:
    """读 cls_classify_news.py 的输出，返回 {news_id: (scope, event_type, time_bucket)}，按 scopes 过滤。"""
    df = pd.read_csv(classified_csv)
    has_tb = "time_bucket" in df.columns
    keep_all = "all" in scopes
    out: Dict[int, Tuple[str, str, str]] = {}
    for i in range(len(df)):
        scope = str(df["scope"].iloc[i]) if pd.notna(df["scope"].iloc[i]) else ""
        if not (keep_all or scope in scopes):
            continue
        et = str(df["event_type"].iloc[i]) if pd.notna(df["event_type"].iloc[i]) else ""
        tb = str(df["time_bucket"].iloc[i]) if has_tb and pd.notna(df["time_bucket"].iloc[i]) else ""
        if time_buckets is not None and tb not in time_buckets:
            continue
        try:
            out[int(df["id"].iloc[i])] = (scope, et, tb)
        except (TypeError, ValueError):
            continue
    tb_msg = "全部" if time_buckets is None else ",".join(sorted(time_buckets))
    logger.info(
        "分类过滤：保留 scope=%s、time_bucket=%s 的新闻 %d 条（来自 %s）",
        ",".join(scopes), tb_msg, len(out), classified_csv.name,
    )
    return out


class TradableUniverse:
    """按交易日维护股票池 + 个股涨跌幅。

    - codes_on(D)：新闻日 D 取「<= D 的最近交易日」当天在市的股票集合（用于过滤）
    - return_for_bucket(code, D, time_bucket)：按时段取涨跌幅
        盘前/盘中 → 发布日当日（第一个 >= D 的交易日）
        尾盘/盘后 → 发布日次日（第一个 > D 的交易日）
    """

    def __init__(
        self,
        date_to_codes: Dict[pd.Timestamp, set],
        code_series: Dict[str, Tuple],
    ):
        import numpy as np
        self._np = np
        self._map = date_to_codes
        self._dates = sorted(date_to_codes.keys())
        self._cache: Dict[pd.Timestamp, set] = {}
        # code -> (按日期升序的 np.datetime64 数组, 对应涨跌幅数组)
        self._code_series = code_series

    def codes_on(self, news_date: pd.Timestamp) -> set:
        if news_date in self._cache:
            return self._cache[news_date]
        import bisect
        i = bisect.bisect_right(self._dates, news_date) - 1
        codes: set = set() if i < 0 else self._map[self._dates[i]]
        self._cache[news_date] = codes
        return codes

    def return_for_bucket(
        self, code: str, news_date: pd.Timestamp, time_bucket: str = ""
    ) -> Tuple[float, object]:
        """返回 (涨跌幅%, 对应交易日)；无数据返回 (nan, NaT)。"""
        np = self._np
        ser = self._code_series.get(code)
        if ser is None:
            return float("nan"), pd.NaT
        dates, pcts = ser
        pub = np.datetime64(news_date.to_pydatetime().date(), "D")
        if time_bucket in ("盘前", "盘中"):
            pos = int(np.searchsorted(dates, pub, side="left"))   # 当日：第一个 >= 发布日
        else:
            pos = int(np.searchsorted(dates, pub, side="right"))  # 次日：第一个 > 发布日
        if pos >= len(dates):
            return float("nan"), pd.NaT
        return float(pcts[pos]), pd.Timestamp(dates[pos])

    def analysis_anchor_date(self, news_date: pd.Timestamp, time_bucket: str) -> pd.Timestamp:
        from cls_news.classify import analysis_anchor_date as _anchor

        return _anchor(news_date, time_bucket, self._dates)


def load_universe(
    universe_csv: Path,
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    *,
    lookback_days: int = 15,
    forward_days: int = 15,
) -> TradableUniverse:
    """从行情大表加载 [min_date - lookback, max_date + forward] 区间的股票池与涨跌幅。

    forward 缓冲保证最近几天新闻也能取到「次日」涨跌幅。
    """
    import numpy as np
    lo = min_date - pd.Timedelta(days=lookback_days)
    hi = max_date + pd.Timedelta(days=forward_days)
    date_to_codes: Dict[pd.Timestamp, set] = defaultdict(set)
    raw: Dict[str, List[Tuple]] = defaultdict(list)  # code -> [(date, pct), ...]
    n_rows = 0
    for chunk in pd.read_csv(
        universe_csv, usecols=["代码", "dt", "涨跌幅(%)"], chunksize=500_000, low_memory=False
    ):
        dt = pd.to_datetime(chunk["dt"], errors="coerce")
        mask = (dt >= lo) & (dt <= hi)
        chunk = chunk[mask]
        dt = dt[mask].dt.normalize()
        if len(chunk) == 0:
            continue
        n_rows += len(chunk)
        pct = pd.to_numeric(chunk["涨跌幅(%)"], errors="coerce").values
        codes = chunk["代码"].astype(str).values
        dts = dt.values.astype("datetime64[D]")
        for d, code in zip(dt, codes):
            date_to_codes[d].add(code)
        for code, d64, p in zip(codes, dts, pct):
            raw[code].append((d64, p))

    code_series: Dict[str, Tuple] = {}
    for code, items in raw.items():
        items.sort(key=lambda x: x[0])
        dates = np.array([d for d, _ in items], dtype="datetime64[D]")
        pcts = np.array([p for _, p in items], dtype=np.float64)
        code_series[code] = (dates, pcts)

    logger.info(
        "股票池加载完成：交易日 %d 个，股票 %d 只，区间 %s ~ %s（命中 %d 行）",
        len(date_to_codes), len(code_series), lo.date(), hi.date(), n_rows,
    )
    return TradableUniverse(dict(date_to_codes), code_series)


def process(
    files: List[Path],
    inverted: Dict[str, List[Tuple[str, str]]],
    idf: Dict[str, float],
    meta: Dict[str, dict],
    breadth: Dict[str, float],
    *,
    top_k: int,
    min_score: float,
    min_terms: int,
    start_date: str | None,
    end_date: str | None,
    universe: "TradableUniverse | None" = None,
    news_class: Dict[int, Tuple[str, str, str]] | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    time_buckets: frozenset[str] | None = ANALYSIS_TIME_BUCKETS,
    trading_dates: np.ndarray | None = None,
) -> pd.DataFrame:
    rows: List[dict] = []
    # 时段过滤：把 HH:MM 转成「当天分钟数」便于比较
    def _to_minutes(hhmm: str | None) -> int | None:
        if not hhmm:
            return None
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)
    t_lo = _to_minutes(start_time)
    t_hi = _to_minutes(end_time)
    for fp in files:
        try:
            df = pd.read_csv(fp)
        except Exception as e:  # noqa: BLE001
            logger.warning("跳过 %s（读取失败：%s）", fp.name, e)
            continue
        if "id" not in df.columns:
            continue
        if start_date or end_date:
            pd_dt = pd.to_datetime(df.get("publish_date"), errors="coerce")
            if start_date:
                df = df[pd_dt >= pd.Timestamp(start_date)]
            if end_date:
                df = df[pd_dt <= pd.Timestamp(end_date)]
        if t_lo is not None or t_hi is not None:
            pt = pd.to_datetime(df.get("publish_time"), errors="coerce")
            mins = pt.dt.hour * 60 + pt.dt.minute
            if t_lo is not None:
                df = df[mins >= t_lo]
                mins = mins[df.index]
            if t_hi is not None:
                df = df[mins <= t_hi]
        n_news = 0
        for _, r in df.iterrows():
            # 分类过滤：只处理在 news_class 里的新闻（已按 scope 预筛）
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
            scores = match_text(text, inverted, idf, breadth)
            if not scores:
                continue
            # 按新闻日期取当日股票池，只保留池内股票
            allowed = None
            news_dt = pd.to_datetime(r.get("publish_date"), errors="coerce")
            if universe is not None:
                allowed = universe.codes_on(news_dt.normalize()) if pd.notna(news_dt) else set()
            ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
            kept = 0
            for code, s in ranked:
                if kept >= top_k:
                    break
                if allowed is not None and code not in allowed:
                    continue
                if s["score"] < min_score or len(s["terms"]) < min_terms:
                    continue
                m = meta.get(code, {})
                pub_time = _clean(r.get("publish_time"))
                if not bucket_val:
                    bucket_val = news_time_bucket(pub_time)
                next_pct, next_date = (float("nan"), pd.NaT)
                if universe is not None and pd.notna(news_dt):
                    next_pct, next_date = universe.return_for_bucket(
                        code, news_dt.normalize(), bucket_val
                    )
                cal = universe._dates if universe is not None else trading_dates
                anchor = calc_analysis_anchor_date(
                    news_dt.normalize() if pd.notna(news_dt) else pd.NaT,
                    bucket_val,
                    cal,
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
                    "code": code,
                    "股票简称": m.get("股票简称", ""),
                    "所属同花顺全球行业": m.get("所属同花顺全球行业", ""),
                    "主营业务": m.get("主营业务", ""),
                    "主营产品名称": m.get("主营产品名称", ""),
                    "next_trade_date": "" if pd.isna(next_date) else pd.Timestamp(next_date).strftime("%Y-%m-%d"),
                    "next_day_pct": "" if pd.isna(next_pct) else round(next_pct, 4),
                    "score": round(s["score"], 3),
                    "n_terms": len(s["terms"]),
                    "stock_term_count": m.get("词条数", 0),
                    "match_terms": "|".join(sorted(s["terms"])),
                    "match_fields": "|".join(sorted(s["fields"])),
                })
                kept += 1
            if kept:
                n_news += 1
        logger.info("%s：命中新闻 %d 条", fp.name, n_news)

    cols = [
        "news_id", "publish_date", "publish_time", "scope", "event_type", "time_bucket",
        "analysis_anchor_date",
        "title", "content", "code", "股票简称", "所属同花顺全球行业", "主营业务", "主营产品名称",
        "next_trade_date", "next_day_pct",
        "score", "n_terms", "stock_term_count", "match_terms", "match_fields",
    ]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    p = argparse.ArgumentParser(
        description="用倒排索引+jieba 把财联社新闻关联到股票主营业务（不用 Aho-Corasick）"
    )
    p.add_argument("--mb-csv", default=str(STOCK_MB_CSV),
                   help="主营业务 CSV 路径")
    p.add_argument("--cls-dir", default=str(RAW_DIR),
                   help="cls 新闻目录（默认 cls_news/data/raw）")
    p.add_argument("--cls-file", default=None, help="只处理单个 cls CSV 文件")
    p.add_argument("--out", default=str(MATCHED_CSV),
                   help="输出 CSV 路径")
    p.add_argument("--top-k", type=int, default=5, help="每条新闻最多保留几只股票")
    p.add_argument("--min-score", type=float, default=3.0, help="得分阈值，低于则丢弃")
    p.add_argument("--min-terms", type=int, default=1,
                   help="至少命中几个不同词条才保留（设 2 可大幅降误报）")
    p.add_argument("--no-industry", action="store_true",
                   help="不把行业词放进索引（更精准、召回更低）")
    p.add_argument("--max-df-ratio", type=float, default=0.3,
                   help="词覆盖股票比例超过该值则视为泛词丢弃（行业词除外）")
    p.add_argument("--breadth-power", type=float, default=0.5,
                   help="业务过宽惩罚指数：越大惩罚越狠（0 表示关闭，五矿资本类用 0.5~1）")
    p.add_argument("--no-breadth-penalty", action="store_true",
                   help="关闭业务过宽惩罚（等价于 --breadth-power 0）")
    p.add_argument("--universe-csv", default=str(UNIVERSE_CSV),
                   help="行情大表，用于按日期取在市股票池")
    p.add_argument("--no-universe-filter", action="store_true",
                   help="关闭股票池过滤（保留所有匹配到的股票）")
    p.add_argument("--classified-csv", default=None,
                   help="cls_classify_news.py 的输出，提供后只处理指定 scope 的新闻")
    p.add_argument("--scope", default="个股",
                   help="配合 --classified-csv：保留的 scope，逗号分隔（如 个股,行业政策；all 表示全部）")
    p.add_argument("--start-date", default=PIPELINE_START_DATE, help="起始发布日期 YYYY-MM-DD")
    p.add_argument("--end-date", default=None, help="结束发布日期 YYYY-MM-DD")
    p.add_argument("--start-time", default=None,
                   help="起始发布时间 HH:MM（按当天时分过滤，如 14:30）")
    p.add_argument("--end-time", default=None,
                   help="结束发布时间 HH:MM（如 15:00）")
    p.add_argument(
        "--time-buckets",
        default="analysis",
        help="保留的 time_bucket，逗号分隔；analysis=尾盘+盘后+次日盘前（默认），all=全部时段",
    )
    p.add_argument(
        "--all-time-buckets",
        action="store_true",
        help="纳入全部时段（等价于 --time-buckets all）",
    )
    args = p.parse_args()

    time_buckets = None if args.all_time_buckets else parse_time_buckets_arg(args.time_buckets)

    mb_csv = Path(args.mb_csv)
    if not mb_csv.exists():
        raise SystemExit(f"未找到主营业务文件：{mb_csv}")

    breadth_power = 0.0 if args.no_breadth_penalty else args.breadth_power
    inverted, idf, meta, breadth = build_index(
        mb_csv,
        use_industry=not args.no_industry,
        max_df_ratio=args.max_df_ratio,
        breadth_power=breadth_power,
    )

    cls_file = Path(args.cls_file) if args.cls_file else None
    files = filter_cls_files_by_date(
        iter_cls_files(Path(args.cls_dir), cls_file),
        args.start_date,
        args.end_date,
    )
    if not files:
        raise SystemExit("未找到任何 cls CSV 文件")
    logger.info("待处理新闻文件 %d 个", len(files))

    news_class = None
    if args.classified_csv:
        cls_path = Path(args.classified_csv)
        if not cls_path.exists():
            raise SystemExit(f"未找到分类文件：{cls_path}（先运行 cls_classify_news.py）")
        scopes = [s.strip() for s in str(args.scope).split(",") if s.strip()]
        news_class = load_news_class(cls_path, scopes, time_buckets=time_buckets)

    lo, hi = _files_date_range(files)
    if args.start_date:
        lo = pd.Timestamp(args.start_date) if lo is None else min(lo, pd.Timestamp(args.start_date))
    if args.end_date:
        hi = pd.Timestamp(args.end_date) if hi is None else max(hi, pd.Timestamp(args.end_date))
    if lo is None or hi is None:
        lo, hi = pd.Timestamp("2000-01-01"), pd.Timestamp.today().normalize()

    universe = None
    uni_csv = Path(args.universe_csv)
    if not args.no_universe_filter:
        if not uni_csv.exists():
            raise SystemExit(f"未找到行情大表：{uni_csv}（如不需要可加 --no-universe-filter）")
        universe = load_universe(uni_csv, lo, hi)

    trading_dates = None
    if universe is not None:
        trading_dates = universe._dates
    elif time_buckets is not None and "盘前" in time_buckets and uni_csv.exists():
        trading_dates = load_trading_calendar(uni_csv, lo, hi)

    out_df = process(
        files, inverted, idf, meta, breadth,
        top_k=args.top_k,
        min_score=args.min_score,
        min_terms=args.min_terms,
        start_date=args.start_date,
        end_date=args.end_date,
        universe=universe,
        news_class=news_class,
        start_time=args.start_time,
        end_time=args.end_time,
        time_buckets=time_buckets,
        trading_dates=trading_dates,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("完成：共 %d 行「新闻×股票」关联，已写入 %s", len(out_df), out_path)


if __name__ == "__main__":
    main()
