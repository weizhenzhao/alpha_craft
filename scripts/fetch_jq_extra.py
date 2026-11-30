#!/usr/bin/env python3
"""拉取聚宽图中尚未使用的数据接口 → data/jq_extra/（优先 csi300）。

数据集（--list 查看）:
  limit_paused     csi300 涨跌停价+停牌标记（日频，2014-06 起）
  st               csi300 ST 标记（get_extras is_st，日频，2014-06 起）
  billboard        全市场龙虎榜（按 code×day 聚合，2016-01 起）
  locked_shares    csi300 限售解禁（历史全量）
  call_auction     csi300 集合竞价（分钟级快照，2014-06 起，逐股断点续传）
  margin_targets   csi300 两融标的（融资/融券，2025 前月度采样+2025 起日频）
  mt_total         全市场两融总括（STK_MT_TOTAL，2010-03 起）
  hk_top10         沪深港通十大成交活跃股（STK_EL_TOP_ACTIVATE，2014-11 起）
  hk_quota         沪深港通额度（STK_ML_QUOTA，2014-11 起）
  hk_hold          csi300 沪深股通持股（STK_HK_HOLD_INFO，季度披露）
  ah_comp          AH 股价对比（STK_AH_PRICE_COMP，2014 起）
  exchange_trade   交易所每日成交概况（STK_EXCHANGE_TRADE_INFO）
  link_rate        沪深港通结算汇率（STK_EXCHANGE_LINK_RATE）
  const_change     沪深港通标的变动（STK_EL_CONST_CHANGE）
  concept          概念板块列表 + 最新成分（399 个概念）
  history_industry csi300 历史行业变更（get_history_industry sw_l1）

用法:
  python3 scripts/fetch_jq_extra.py --list
  python3 scripts/fetch_jq_extra.py --datasets limit_paused,st,hk_top10   # 指定
  python3 scripts/fetch_jq_extra.py --all                                # 全部
  所有数据集支持断点续传（重复运行自动跳过已完成部分）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_daily"))
from jq_common import jq_auth, load_trade_days  # noqa: E402

OUT_DIR = ROOT / "data" / "jq_extra"
CSI300_CONST_CSV = ROOT / "data" / "csi300_jq" / "csi300_jq_constituents.csv"
TRADE_DAYS_CSV = ROOT / "data" / "csi800_jq" / "csi800_jq_trade_days.csv"

FINANCE_ROWS_LIMIT = 5000


def log(msg: str) -> None:
    print(msg, flush=True)


def out_path(name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / name


def load_csi300_union_codes() -> list[str]:
    """csi300 历史成分并集（jq 代码）。"""
    df = pd.read_csv(CSI300_CONST_CSV, encoding="utf-8-sig")
    codes = sorted(df["jq_code"].astype(str).unique())
    log(f"csi300 历史成分并集: {len(codes)} 只")
    return codes


def load_trade_days_list(start: str, end: str) -> list[str]:
    days = load_trade_days(start, end, source="jq")
    log(f"交易日 {start} ~ {end}: {len(days)} 天")
    return days


def append_csv(df: pd.DataFrame, path: Path, keys: list[str]) -> int:
    """按 keys 去重合并写入（新数据覆盖旧行）。返回总行数。"""
    if df.empty:
        return count_rows(path)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        combined = pd.concat([old, df.astype(old.dtypes.dtype) if False else df], ignore_index=True)
    else:
        combined = df
    combined = combined.drop_duplicates(subset=keys, keep="last")
    combined = combined.sort_values(keys).reset_index(drop=True)
    combined.to_csv(path, index=False, encoding="utf-8-sig")
    return len(combined)


def count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8-sig") as f:
        return max(0, sum(1 for _ in f) - 1)


def last_date_in_csv(path: Path, col: str) -> str | None:
    """读 csv 日期列的最大值（只扫单列），无文件/空表返回 None。"""
    if not path.exists():
        return None
    s = pd.read_csv(path, usecols=[col])[col].dropna().astype(str).str[:10]
    return s.max() or None


def days_after(days: list[str], date_str: str | None) -> list[str]:
    """返回 days 中晚于 date_str 的部分（date_str 为 None 返回全部）。"""
    if not date_str:
        return days
    return [d for d in days if d > date_str]


def merge_csv(df: pd.DataFrame, path: Path, keys: list[str], drop_cols=("id",)) -> int:
    """新数据与已有 csv 按 keys 去重合并（新覆盖旧）。返回总行数。"""
    if df.empty:
        return count_rows(path)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(subset=keys, keep="last")
    df = df.sort_values(keys).reset_index(drop=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return len(df)


def chunk_dates(days: list[str], size: int) -> list[tuple[str, str]]:
    return [(days[i], days[min(i + size - 1, len(days) - 1)]) for i in range(0, len(days), size)]


# ---------------------------------------------------------------------------
# 1. limit_paused — csi300 涨跌停价 + 停牌
# ---------------------------------------------------------------------------

def fetch_limit_paused(start: str, end: str) -> None:
    from jqdatasdk import get_price

    codes = load_csi300_union_codes()
    path = out_path("csi300_limit_paused_daily.csv")
    # 增量：从已有数据最大日期之后开始
    last = last_date_in_csv(path, "time")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return

    parts: list[pd.DataFrame] = []
    n_new = 0
    windows = chunk_dates(days, 5)
    for i, (d1, d2) in enumerate(windows, 1):
        try:
            df = get_price(codes, start_date=d1, end_date=d2, frequency="daily",
                           fields=["close", "paused", "high_limit", "low_limit"],
                           fq="pre", panel=False, skip_paused=False)
        except Exception as exc:
            log(f"  [{i}/{len(windows)}] {d1}~{d2} 失败: {exc}")
            continue
        if df is not None and not df.empty:
            parts.append(df)
            n_new += len(df)
        if i % 20 == 0:
            log(f"  进度 {i}/{len(windows)} 窗口，累计 {n_new} 行")
    if parts:
        total = append_csv(pd.concat(parts, ignore_index=True), path, ["time", "code"])
        log(f"已写入 {path.name}: 新增 {n_new} 行，总计 {total} 行")
    else:
        log("无新数据")


# ---------------------------------------------------------------------------
# 2. st — csi300 ST 标记
# ---------------------------------------------------------------------------

def fetch_st(start: str, end: str) -> None:
    from jqdatasdk import get_extras

    codes = load_csi300_union_codes()
    path = out_path("csi300_is_st_daily.csv")
    # 增量：从已有数据最大日期之后开始
    last = last_date_in_csv(path, "date")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return

    parts = []
    batch = 100
    for i in range(0, len(codes), batch):
        codes_b = codes[i:i + batch]
        try:
            df = get_extras("is_st", codes_b, start_date=start, end_date=end, df=True)
        except Exception as exc:
            log(f"  批次 {i // batch + 1} 失败: {exc}")
            continue
        if df is None or df.empty:
            continue
        long = df.stack().rename("is_st").reset_index()
        long.columns = ["date", "code", "is_st"]
        parts.append(long)
        log(f"  批次 {i // batch + 1}: {len(codes_b)} 只 × {len(df)} 天")
    if not parts:
        log("无新数据")
        return
    total = merge_csv(pd.concat(parts, ignore_index=True), path, ["date", "code"], drop_cols=())
    log(f"已写入 {path.name}: 总计 {total} 行")


# ---------------------------------------------------------------------------
# 3. billboard — 全市场龙虎榜（聚合）
# ---------------------------------------------------------------------------

def fetch_billboard(start: str, end: str) -> None:
    from jqdatasdk import get_billboard_list

    path = out_path("market_billboard_daily_agg.csv")
    last = last_date_in_csv(path, "day")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return

    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    parts = []
    for i, (d1, d2) in enumerate(chunk_dates(days, 20), 1):
        try:
            raw = get_billboard_list(start_date=d1, end_date=d2)
        except Exception as exc:
            log(f"  窗口 {d1}~{d2} 失败: {exc}")
            continue
        if raw is None or raw.empty:
            continue
        raw["day"] = pd.to_datetime(raw["day"]).dt.strftime("%Y-%m-%d")
        agg = raw.groupby(["day", "code"], as_index=False).agg(
            records=("rank", "count"),
            buy_value=("buy_value", "sum"),
            sell_value=("sell_value", "sum"),
            net_value=("net_value", "sum"),
            total_value=("total_value", "sum"),
            amount=("amount", "max"),
            abnormal_codes=("abnormal_code", lambda s: "|".join(sorted({str(int(x)) for x in s.dropna().unique()}))),
        )
        parts.append(agg)
        log(f"  窗口 {i}: {d1}~{d2}，{raw['day'].nunique()} 天，聚合后 {len(agg)} 行")
    if not parts:
        log("无新数据")
        return
    total = merge_csv(pd.concat(parts, ignore_index=True), path, ["day", "code"], drop_cols=())
    log(f"已写入 {path.name}: 总计 {total} 行")


# ---------------------------------------------------------------------------
# 4. locked_shares — csi300 限售解禁
# ---------------------------------------------------------------------------

def fetch_locked_shares() -> None:
    from jqdatasdk import get_locked_shares

    codes = load_csi300_union_codes()
    path = out_path("csi300_locked_shares.csv")
    # 增量：解禁事件历史不变，只需补「未来解禁」的新公告与最近未覆盖的日期
    last = last_date_in_csv(path, "day")
    if last:
        start = (pd.Timestamp(last) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")  # 回看 7 天防漏
        log(f"已有数据至 {last}，从 {start} 起补拉（含未来解禁预告）")
    else:
        start = "2005-01-01"
    parts = []
    batch = 100
    for i in range(0, len(codes), batch):
        try:
            df = get_locked_shares(stock_list=codes[i:i + batch],
                                   start_date=start, end_date=str(date.today()))
        except Exception as exc:
            log(f"  批次 {i // batch + 1} 失败: {exc}")
            continue
        if df is not None and len(df):
            parts.append(df)
            log(f"  批次 {i // batch + 1}: {len(df)} 行")
    if not parts:
        log("无数据")
        return
    total = merge_csv(pd.concat(parts, ignore_index=True), path, ["day", "code"], drop_cols=())
    log(f"已写入 {path.name}: 总计 {total} 行")


# ---------------------------------------------------------------------------
# 5. call_auction — csi300 集合竞价（逐股断点续传）
# ---------------------------------------------------------------------------

def fetch_call_auction(start: str, end: str) -> None:
    from jqdatasdk import get_call_auction

    codes = load_csi300_union_codes()
    path = out_path("csi300_call_auction.csv")
    # 增量：读每股已有最大日期，只补缺失区间（首日按需回补近 ~4 年）
    per_code_last: dict[str, str] = {}
    if path.exists():
        ta = pd.read_csv(path, usecols=["code", "time"])
        ta["day"] = ta["time"].astype(str).str[:10]
        per_code_last = ta.groupby("code")["day"].max().to_dict()
        log(f"已有 {len(per_code_last)} 只，最新 {max(per_code_last.values())}")
    # start 仅作首次回补起点下限；已有数据每股从各自最大日期+1 续拉
    year_chunks_cache: dict[tuple[str, str], list[tuple[str, str]]] = {}

    def _chunks(y_start: str, y_end: str) -> list[tuple[str, str]]:
        key = (y_start[:4], y_end[:4])
        if key not in year_chunks_cache:
            lst = []
            for y in range(int(y_start[:4]), int(y_end[:4]) + 1):
                y1 = max(y_start, f"{y}-01-01")
                y2 = min(y_end, f"{y}-12-31")
                if y1 <= y2:
                    lst.append((y1, y2))
            year_chunks_cache[key] = lst
        return year_chunks_cache[key]

    prog = path.with_suffix(".progress.json")
    done: set[str] = set()
    if prog.exists():
        done = set(json.loads(prog.read_text()))

    n_done = 0
    n_skip = 0
    pending: list[pd.DataFrame] = []

    def _flush() -> None:
        """把 pending 增量合并进 CSV，再同步进度文件（保证进度与落盘一致）。"""
        if not pending:
            return
        chunk = pd.concat(pending, ignore_index=True)
        pending.clear()
        if path.exists():
            old_df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
            chunk = pd.concat([old_df, chunk], ignore_index=True)
        chunk = chunk.drop_duplicates(subset=["code", "time"], keep="last")
        chunk = chunk.sort_values(["time", "code"]).reset_index(drop=True)
        chunk.to_csv(path, index=False, encoding="utf-8-sig")

    for code in codes:
        key = f"{code}:{end}"
        if key in done:
            n_skip += 1
            continue
        last = per_code_last.get(code)
        c_start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if last else start
        if c_start > end:
            done.add(key)  # 已到 end，标记完成避免重复扫描
            n_skip += 1
            continue
        stock_parts = []
        try:
            for y1, y2 in _chunks(c_start, end):
                df = get_call_auction([code], start_date=y1, end_date=y2)
                if df is not None and len(df):
                    df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
                    stock_parts.append(df)
        except Exception as exc:
            log(f"  {code} 失败: {exc}")
            continue
        if stock_parts:
            pending.append(pd.concat(stock_parts, ignore_index=True))
            n_done += 1
            done.add(key)
            if n_done % 50 == 0:
                _flush()
                prog.write_text(json.dumps(sorted(done)))
                log(f"  本轮新增 {n_done} 只（跳过 {n_skip}），文件 {path.stat().st_size / 1e6:.0f} MB")
        time.sleep(0.05)
    _flush()
    prog.write_text(json.dumps(sorted(done)))
    log(f"call_auction 完成：本轮新增 {n_done} 只，跳过 {n_skip} 只")


# ---------------------------------------------------------------------------
# 6. margin_targets — csi300 两融标的
# ---------------------------------------------------------------------------

def fetch_margin_targets(start: str, end: str) -> None:
    from jqdatasdk import get_margincash_stocks, get_marginsec_stocks

    codes = set(load_csi300_union_codes())
    path = out_path("csi300_margin_targets.csv")
    # 增量：从已有数据最大日期之后开始（仍保持 2025 前月度采样规则，但增量期一般都 >= 2025）
    last = last_date_in_csv(path, "date")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    sampled = list(days)
    log(f"增量拉取 {len(sampled)} 天")

    todo = sampled

    rows = []
    for i, d in enumerate(todo, 1):
        try:
            cash = set(get_margincash_stocks(date=d))
            sec = set(get_marginsec_stocks(date=d))
        except Exception as exc:
            log(f"  {d} 失败: {exc}")
            continue
        for c in sorted(codes & (cash | sec)):
            rows.append({"date": d, "code": c,
                         "margincash": int(c in cash), "marginsec": int(c in sec)})
        if i % 60 == 0:
            log(f"  进度 {i}/{len(todo)}")
    if not rows:
        log("无新数据")
        return
    total = merge_csv(pd.DataFrame(rows), out_path("csi300_margin_targets.csv"), ["date", "code"], drop_cols=())
    log(f"已写入 csi300_margin_targets.csv: 新增 {len(rows)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# finance.run_query 通用分窗拉取
# ---------------------------------------------------------------------------

def run_query_windows(table, date_col: str, windows: list[tuple[str, str]], label: str,
                      extra_filter=None) -> pd.DataFrame:
    from jqdatasdk import query
    parts = []
    for i, (d1, d2) in enumerate(windows, 1):
        q = query(table).filter(getattr(table, date_col) >= d1, getattr(table, date_col) <= d2)
        if extra_filter is not None:
            q = q.filter(extra_filter)
        try:
            df = finance_run(q)
        except Exception as exc:
            log(f"  窗口 {d1}~{d2} 失败: {exc}")
            continue
        if df is not None and len(df):
            parts.append(df)
        if i % 10 == 0:
            total = sum(len(p) for p in parts)
            log(f"  [{label}] 进度 {i}/{len(windows)} 窗口，累计 {total} 行")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def finance_run(q):
    from jqdatasdk import finance
    return finance.run_query(q)


def save_query_result(df: pd.DataFrame, path: Path, keys: list[str], drop_cols=("id",)) -> None:
    if df.empty:
        log(f"{path.name}: 无数据")
        return
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = df.drop_duplicates(subset=keys, keep="last")
    df = df.sort_values(keys).reset_index(drop=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"已写入 {path.name}: {len(df)} 行")


def month_windows(days: list[str], per_window_days: int) -> list[tuple[str, str]]:
    return chunk_dates(days, per_window_days)


# ---------------------------------------------------------------------------
# 7. mt_total — 全市场两融总括
# ---------------------------------------------------------------------------

def fetch_mt_total(start: str, end: str) -> None:
    from jqdatasdk import finance
    _ = finance.STK_MT_TOTAL
    path = out_path("market_mt_total_daily.csv")
    last = last_date_in_csv(path, "date")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(max(start, "2014-01-01"), end)
    if not days:
        log("区间内无交易日，跳过")
        return
    df = run_query_windows(finance.STK_MT_TOTAL, "date", chunk_dates(days, 400), "MT_TOTAL")
    total = merge_csv(df, path, ["date", "exchange_code"])
    log(f"已写入 {path.name}: 新增 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 8. hk_top10 — 沪深港通十大成交活跃股
# ---------------------------------------------------------------------------

def fetch_hk_top10(start: str, end: str) -> None:
    from jqdatasdk import finance
    _ = finance.STK_EL_TOP_ACTIVATE
    path = out_path("market_hk_top10_active.csv")
    last = last_date_in_csv(path, "day")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    df = run_query_windows(finance.STK_EL_TOP_ACTIVATE, "day", chunk_dates(days, 30), "TOP_ACTIVATE")
    if "name" in df.columns:
        df["name"] = df["name"].str.strip()
    total = merge_csv(df, path, ["day", "link_id", "rank", "code"])
    log(f"已写入 {path.name}: 新增 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 9. hk_quota — 沪深港通额度
# ---------------------------------------------------------------------------

def fetch_hk_quota(start: str, end: str) -> None:
    from jqdatasdk import finance
    _ = finance.STK_ML_QUOTA
    path = out_path("market_ml_quota_daily.csv")
    last = last_date_in_csv(path, "day")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    df = run_query_windows(finance.STK_ML_QUOTA, "day", chunk_dates(days, 180), "ML_QUOTA")
    total = merge_csv(df, path, ["day", "link_id", "currency_id"])
    log(f"已写入 {path.name}: 新增 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 10. hk_hold — csi300 沪深股通持股（季度披露）
# ---------------------------------------------------------------------------

def fetch_hk_hold(start: str, end: str) -> None:
    from jqdatasdk import finance, query
    _ = finance.STK_HK_HOLD_INFO
    codes = load_csi300_union_codes()
    path = out_path("csi300_hk_hold.csv")
    last = last_date_in_csv(path, "day")
    if last:
        log(f"已有数据至 {last}（季度披露），增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    windows = chunk_dates(days, 90)
    parts = []
    batch = 100
    for bi in range(0, len(codes), batch):
        codes_b = codes[bi:bi + batch]
        filt = finance.STK_HK_HOLD_INFO.code.in_(codes_b)
        df = run_query_windows(finance.STK_HK_HOLD_INFO, "day", windows, f"HK_HOLD b{bi // batch + 1}", extra_filter=filt)
        if len(df):
            parts.append(df)
            log(f"  代码批次 {bi // batch + 1}: {len(df)} 行")
    combined = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    total = merge_csv(combined, path, ["day", "link_id", "code"])
    log(f"已写入 {path.name}: 新增 {len(combined)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 11. ah_comp — AH 股价对比
# ---------------------------------------------------------------------------

def fetch_ah_comp(start: str, end: str) -> None:
    from jqdatasdk import finance
    _ = finance.STK_AH_PRICE_COMP
    path = out_path("market_ah_price_daily.csv")
    last = last_date_in_csv(path, "day")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    df = run_query_windows(finance.STK_AH_PRICE_COMP, "day", chunk_dates(days, 30), "AH_COMP")
    total = merge_csv(df, path, ["day", "a_code"])
    log(f"已写入 {path.name}: 新增 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 12. exchange_trade — 交易所每日成交概况
# ---------------------------------------------------------------------------

def fetch_exchange_trade(start: str, end: str) -> None:
    from jqdatasdk import finance
    _ = finance.STK_EXCHANGE_TRADE_INFO
    path = out_path("market_exchange_trade_daily.csv")
    last = last_date_in_csv(path, "date")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(max(start, "2014-01-01"), end)
    if not days:
        log("区间内无交易日，跳过")
        return
    df = run_query_windows(finance.STK_EXCHANGE_TRADE_INFO, "date", chunk_dates(days, 400), "EXCH_TRADE")
    total = merge_csv(df, path, ["date", "exchange_code"])
    log(f"已写入 {path.name}: 新增 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 13. link_rate — 沪深港通结算汇率
# ---------------------------------------------------------------------------

def fetch_link_rate(start: str, end: str) -> None:
    from jqdatasdk import finance
    _ = finance.STK_EXCHANGE_LINK_RATE
    path = out_path("market_link_rate_daily.csv")
    last = last_date_in_csv(path, "day")
    if last:
        log(f"已有数据至 {last}，增量拉取之后")
        start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > end:
        log("已是最新，跳过")
        return
    days = load_trade_days_list(start, end)
    if not days:
        log("区间内无交易日，跳过")
        return
    df = run_query_windows(finance.STK_EXCHANGE_LINK_RATE, "day", chunk_dates(days, 400), "LINK_RATE")
    total = merge_csv(df, path, ["day", "link_id"])
    log(f"已写入 {path.name}: 新增 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 14. const_change — 沪深港通标的变动
# ---------------------------------------------------------------------------

def fetch_const_change() -> None:
    from jqdatasdk import finance
    t = finance.STK_EL_CONST_CHANGE
    path = out_path("market_el_const_change.csv")
    last = last_date_in_csv(path, "change_date")
    if last:
        # 回看 1 年，覆盖已公布但未生效的调整记录
        start = max("2014-01-01", (pd.Timestamp(last) - pd.Timedelta(days=365)).strftime("%Y-%m-%d"))
        log(f"已有数据至 {last}，回看至 {start} 补拉")
        windows = [(start, str(date.today()))]
    else:
        windows = [(f"{y}-01-01", f"{y}-12-31") for y in range(2014, date.today().year + 1)]
    df = run_query_windows(t, "change_date", windows, "CONST_CHANGE")
    total = merge_csv(df, path, ["change_date", "link_id", "code", "direction"])
    log(f"已写入 {path.name}: 查得 {len(df)} 行，总计 {total} 行")


# ---------------------------------------------------------------------------
# 15. concept — 概念板块
# ---------------------------------------------------------------------------

def fetch_concept() -> None:
    """[已停用] 聚宽概念板块 → 2026-11 起改用同花顺概念(scripts/ingest_ths_concept.py)。

    保留函数仅防旧调用报错；SC 码量化链路(vote2/top3)用现有存量文件即可。"""
    log("concept 数据集已停用: 概念列表/成分改由 scripts/ingest_ths_concept.py 消化同花顺导出;"
        "聚宽 SC 码存量文件保留供 vote2/top3 量化链路使用")


def fetch_concept_perf(start: str, end: str) -> None:
    """全 A 日行情 (close/paused) → market_concept_stock_daily.csv。

    热力图/排行已改用同花顺概念指数 ret_concept, 此文件现仅供:
    ① 概念下钻弹窗个股今日/5日涨跌; ② 服务端 concept_members API。
    成分代码表改读 data/ths_concept/concept_members_latest.csv(含北交所, 但聚宽无其行情, 自动缺)。"""
    from jqdatasdk import get_price

    members = ROOT / "data" / "ths_concept" / "concept_members_latest.csv"
    if not members.exists():
        members = out_path("concept_members_latest.csv")   # 兼容: 未消化 THS 时退回旧表
    if not members.exists():
        log("缺少概念成分表, 先跑 --datasets concept 或 scripts/ingest_ths_concept.py")
        return
    codes_all = sorted(pd.read_csv(members, usecols=["jq_code"])["jq_code"].astype(str).unique())
    codes = [c for c in codes_all if c.endswith((".XSHE", ".XSHG"))]
    n_bj = len(codes_all) - len(codes)
    if n_bj:
        log(f"跳过北交所 {n_bj} 只（聚宽无行情，下钻时显示无行情）")
    days = load_trade_days(start, end, source="jq")
    path = out_path("market_concept_stock_daily.csv")
    last = last_date_in_csv(path, "date")
    if last:
        days = [d for d in days if d > last]
        log(f"已有数据至 {last}, 增量 {len(days)} 个交易日")
    if not days:
        log("无新数据")
        return
    log(f"全 A 代码: {len(codes)} 只, 回补/增量 {len(days)} 天")

    windows = chunk_dates(days, 3)  # 全A × 3天 一批
    rows: list[pd.DataFrame] = []
    for i, (d1, d2) in enumerate(windows, 1):
        for attempt in (1, 2, 3):
            try:
                df = get_price(codes, start_date=d1, end_date=d2, frequency="daily",
                               fields=["close", "paused"], fq="pre",
                               panel=False, skip_paused=False)
                break
            except Exception as exc:
                # 聚宽对单只无效代码（次新股未入库等）会抛异常搞挂整批：
                # 从错误信息里提取坏代码剔除后立即重试，不消耗重试次数
                m = re.search(r"无效的证券代码[:\s]*'([A-Z0-9.]+)'", str(exc))
                if m and m.group(1) in codes:
                    bad = m.group(1)
                    codes = [c for c in codes if c != bad]
                    log(f"剔除无效代码 {bad}（聚宽无行情），剩余 {len(codes)} 只，重试")
                    continue
                if attempt == 3:
                    log(f"[{i}/{len(windows)}] {d1}~{d2} 三次失败, 跳过: {exc}")
                    df = pd.DataFrame()
                    break
                time.sleep(3 * attempt)
        if df is None or df.empty:
            continue
        df = df.rename(columns={"time": "date", "code": "jq_code"})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df[["date", "jq_code", "close", "paused"]]
        rows.append(df)
        log(f"[{i}/{len(windows)}] {d1}~{d2}: {len(df)} 行")
        if len(rows) >= 20:
            append_csv(pd.concat(rows, ignore_index=True), path, ["date", "jq_code"])
            rows = []
    if rows:
        append_csv(pd.concat(rows, ignore_index=True), path, ["date", "jq_code"])
    log(f"完成 → {path.name}")


# ---------------------------------------------------------------------------
# 16. history_industry — csi300 历史行业变更
# ---------------------------------------------------------------------------

def fetch_history_industry() -> None:
    from jqdatasdk import get_history_industry, get_industries

    codes = load_csi300_union_codes()
    path = out_path("csi300_history_industry_sw_l1.csv")
    # 行业代码 → 名称（get_industries sw_l1）
    try:
        imap = get_industries("sw_l1")
        imap = imap.reset_index().rename(columns={"index": "industry_code"}) if "industry_code" not in imap.columns else imap
        code_to_name = {str(k): normalize_sw_name(v) for k, v in zip(imap.iloc[:, 0].astype(str), imap["name"])}
    except Exception:
        code_to_name = {}
    parts = []
    batch = 100
    for i in range(0, len(codes), batch):
        codes_b = codes[i:i + batch]
        try:
            resp = get_history_industry("sw_l1", securities=codes_b)
        except Exception as exc:
            log(f"  批次 {i // batch + 1} 失败: {exc}")
            continue
        if resp is None or len(resp) == 0:
            continue
        # 返回 DataFrame: code(行业代码), start_date, end_date, stock
        df = resp.copy()
        df["code"] = df["code"].astype(str)
        df["industry_name"] = df["code"].map(code_to_name).fillna("")
        df["industry_name"] = df["industry_name"].apply(normalize_sw_name)
        df = df.rename(columns={"stock": "jq_code"})[["jq_code", "code", "start_date", "end_date", "industry_name"]]
        parts.append(df)
        log(f"  批次 {i // batch + 1}: {len(df)} 行")
    if not parts:
        log("无数据")
        return
    df = pd.concat(parts, ignore_index=True)
    # 增量合并：与已有文件按 (jq_code, start_date, code) 去重（新覆盖旧）
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(subset=["jq_code", "start_date", "code"], keep="last")
    df = df.sort_values(["jq_code", "start_date"]).reset_index(drop=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"已写入 {path.name}: {len(df)} 行")


def normalize_sw_name(name: str) -> str:
    """申万行业名去尾部罗马数字，如 银行I → 银行。"""
    import re
    s = str(name).strip()
    return re.sub(r"[IVX]+$", "", s).strip()


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------

HIST_START = "2014-06-16"   # csi300 jq 成分数据起点
TODAY = date.today().strftime("%Y-%m-%d")

# 每个交易日盘后增量更新（快、便宜）
DAILY_DATASETS = [
    "limit_paused",    # 涨跌停/停牌（可买性过滤）
    "st",              # ST 标记
    "margin_targets",  # 两融标的
    "mt_total",        # 两融总括
    "billboard",       # 龙虎榜
    "hk_top10",        # 北向十大活跃股
    "hk_quota",        # 沪深港通额度
    "ah_comp",         # AH 对比
    "exchange_trade",  # 交易所成交概况
    "link_rate",       # 结算汇率
    "const_change",    # 沪深港通标的变动
    "hk_hold",         # 沪深股通持股（季度披露，多数日子自动跳过）
    "call_auction",    # 集合竞价（每股增量，日更成本低）
    "concept_perf",    # 全 A 日行情（概念下钻个股涨跌用，日更；热力图已改同花顺指数口径）
]
# 周度更新即可（事件基本不变或变化极慢）
WEEKLY_DATASETS = [
    "locked_shares",     # 限售解禁（回看 7 天补拉）
    "history_industry",  # 行业变更（低频事件）
]

DATASETS = {name: fn for name, fn in {
    "limit_paused":     lambda: fetch_limit_paused(HIST_START, TODAY),
    "st":               lambda: fetch_st(HIST_START, TODAY),
    "billboard":        lambda: fetch_billboard("2016-01-04", TODAY),
    "locked_shares":    fetch_locked_shares,
    "call_auction":     lambda: fetch_call_auction(HIST_START, TODAY),
    "margin_targets":   lambda: fetch_margin_targets(HIST_START, TODAY),
    "mt_total":         lambda: fetch_mt_total("2010-03-31", TODAY),
    "hk_top10":         lambda: fetch_hk_top10("2014-11-17", TODAY),
    "hk_quota":         lambda: fetch_hk_quota("2014-11-17", TODAY),
    "hk_hold":          lambda: fetch_hk_hold("2017-03-17", TODAY),
    "ah_comp":          lambda: fetch_ah_comp("2014-01-01", TODAY),
    "exchange_trade":   lambda: fetch_exchange_trade("2005-01-01", TODAY),
    "link_rate":        lambda: fetch_link_rate("2014-11-17", TODAY),
    "const_change":     fetch_const_change,
    "concept":          fetch_concept,
    "history_industry": fetch_history_industry,
    "concept_perf":     lambda: fetch_concept_perf("2024-09-01", TODAY),
}.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", type=str, default=None, help="逗号分隔的数据集名")
    ap.add_argument("--all", action="store_true", help="拉取全部")
    ap.add_argument("--daily", action="store_true", help="每日盘后组（DAILY_DATASETS）")
    ap.add_argument("--weekly", action="store_true", help="每周组（WEEKLY_DATASETS）")
    ap.add_argument("--list", action="store_true", help="列出数据集")
    args = ap.parse_args()

    if args.list:
        for name in DATASETS:
            group = "daily" if name in DAILY_DATASETS else "weekly"
            print(f"{name}\t{group}")
        return

    if args.all:
        todo = list(DATASETS)
    elif args.daily:
        todo = DAILY_DATASETS
    elif args.weekly:
        todo = WEEKLY_DATASETS
    elif args.datasets:
        todo = [d.strip() for d in args.datasets.split(",") if d.strip()]
        unknown = [d for d in todo if d not in DATASETS]
        if unknown:
            ap.error(f"未知数据集: {unknown}（--list 查看）")
    else:
        ap.error("需要 --datasets / --all / --daily / --weekly 之一")

    jq_auth()
    t0 = time.time()
    results = {}
    for name in todo:
        log(f"\n===== {name} 开始 ({time.strftime('%H:%M:%S')}) =====")
        t1 = time.time()
        try:
            DATASETS[name]()
            results[name] = f"OK ({time.time() - t1:.0f}s)"
        except Exception as exc:
            import traceback
            traceback.print_exc()
            results[name] = f"FAIL: {exc}"
        log(f"===== {name} {results[name]} =====")

    log("\n===== 汇总 =====")
    for name, r in results.items():
        log(f"  {name}: {r}")
    log(f"总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
