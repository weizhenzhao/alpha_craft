#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
沪深300 分钟线抓取（聚宽 get_price 1m, 前复权）→ /Volumes/Elements/宽聚数据/minute_csi300/
================================================================================
输出格式与已有 CSI800 分钟数据完全一致（每天一个 CSV, 列:
  code,open,close,low,high,volume,money,factor,high_limit,low_limit,avg,pre_close,paused,时间）,
方便 scripts/test_intraday_csi800.py 等脚本直接复用。

成分股: 按聚宽历史成分快照逐日解析（data/csi800_jq/csi800_jq_constituents.csv 是
        中证800成分表, 沪深300 是其子集 —— 先从本地快照推出每日 300 成分,
        无法解析的日子调 get_index_stocks('000300.XSHG') 现场拉）。

断点续传: 已存在且行数>0 的日期文件自动跳过; --force 强制重抓。

用法:
  python3 scripts/fetch_minute_csi300.py --start 2026-01-01 --end 2026-12-31
  python3 scripts/fetch_minute_csi300.py --start 2026-09-01   # end 默认今天
"""
import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data_daily"))

from data_daily.jq_common import (  # noqa: E402
    build_daily_codes_jq,
    jq_auth,
    load_trade_days,
)

OUT_DIR = "/Volumes/Elements/宽聚数据/minute_csi300"
CSI300_INDEX = "000300.XSHG"
FIELDS = ["open", "close", "low", "high", "volume", "money", "factor",
          "high_limit", "low_limit", "avg", "pre_close", "paused"]
COL_ORDER = ["code", "open", "close", "low", "high", "volume", "money", "factor",
             "high_limit", "low_limit", "avg", "pre_close", "paused", "时间"]


def daily_csi300_codes(trade_days: list[str]) -> dict[str, list[str]]:
    """每日沪深300成分（jq代码）。
    优先本地: csi800 成分快照按 800 内权重推 300 子集不可靠, 故直接逐日调
    get_index_stocks('000300.XSHG')——300只×240天也就几百次调用, 可接受。"""
    jq_auth()
    from jqdatasdk import get_index_stocks
    out = {}
    for i, d in enumerate(trade_days, 1):
        try:
            codes = sorted(str(c) for c in get_index_stocks(CSI300_INDEX, date=d))
        except Exception as e:
            print(f"  [{i}/{len(trade_days)}] {d} 成分拉取失败: {e}", flush=True)
            codes = []
        out[d] = codes
    return out


def fetch_one_day(d: str, codes: list[str]) -> int:
    """抓单日 300 只 × 1分钟bar, 写 minute_csi300/<date>.csv。返回行数。"""
    from jqdatasdk import get_price
    out_path = os.path.join(OUT_DIR, f"{d}.csv")
    if not codes:
        return -1
    df = get_price(
        codes,
        start_date=f"{d} 09:00:00",
        end_date=f"{d} 15:15:00",
        frequency="1m",
        fields=FIELDS,
        fq="pre",           # 前复权, 与既有 CSI800 分钟数据一致
        skip_paused=False,  # 保留停牌bar(paused=1), 与既有格式一致
        panel=False,
    )
    if df is None or df.empty:
        return -1
    df = df.reset_index()
    # panel=False 多标的返回: time列(naive datetime) + code列; 'index' 是无用行号
    df = df.drop(columns=["index"], errors="ignore")
    df = df.rename(columns={"time": "时间"})
    df["时间"] = pd.to_datetime(df["时间"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df[COL_ORDER].sort_values(["code", "时间"])
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="起始日 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="结束日, 默认今天")
    ap.add_argument("--force", action="store_true", help="已有文件也重抓")
    args = ap.parse_args()

    end = args.end or pd.Timestamp.now().strftime("%Y-%m-%d")
    os.makedirs(OUT_DIR, exist_ok=True)

    jq_auth()
    trade_days = load_trade_days(args.start, end, source="jq")
    # 只保留真正能拉到分钟数据的日期（聚宽分钟数据只保留最近几年, 太早的日期会返回空）
    todo = [d for d in trade_days
            if args.force or not os.path.exists(os.path.join(OUT_DIR, f"{d}.csv"))]
    print(f"交易日 {len(trade_days)} 天, 待抓 {len(todo)} 天 → {OUT_DIR}")
    if not todo:
        return

    # 成分股逐日拉取（jq 配额友好: get_index_stocks 很便宜）
    codes_map = daily_csi300_codes(todo)
    n_ok, n_empty = 0, 0
    t0 = time.time()
    for i, d in enumerate(todo, 1):
        codes = codes_map.get(d) or []
        rows = fetch_one_day(d, codes)
        if rows > 0:
            n_ok += 1
            print(f"[{i}/{len(todo)}] {d}: {rows} 行 ({len(codes)} 只) ✓", flush=True)
        else:
            n_empty += 1
            print(f"[{i}/{len(todo)}] {d}: 空/失败 (成分 {len(codes)} 只)", flush=True)
        if i % 20 == 0:
            print(f"  ... 已 {i}/{len(todo)} 天, 用时 {time.time()-t0:.0f}s", flush=True)
    print(f"完成: 成功 {n_ok} 天, 空 {n_empty} 天, 总用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
