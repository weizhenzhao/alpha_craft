#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 iFinD basic_data_service 拉取股票主营业务、简称、主营产品名称、行业等，并保存为 CSV。

接口与 ths_merge_quotes_basic.py 一致：
  POST https://quantapi.51ifind.com/api/v1/basic_data_service

指标：
  - ths_main_businuess_stock（主营业务，indiparams: 查询日期）
  - ths_stock_short_name_stock（股票简称）
  - ths_mo_product_name_stock（主营产品名称）
  - ths_the_hrfg_industry_stock（所属同花顺全球行业，indiparams: 层级, 查询日期）

示例：
  python3 ths_fetch_stock_main_business.py
  python3 ths_fetch_stock_main_business.py --codes "601138.SH,600519.SH"
  python3 ths_fetch_stock_main_business.py --query-date 2026-05-28 --batch-size 50
  python3 ths_fetch_stock_main_business.py --codes-file data/my_codes.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, List, Tuple

import pandas as pd
import requests

pd.set_option("display.unicode.ambiguous_as_wide", True)
pd.set_option("display.unicode.east_asian_width", True)

GET_ACCESS_TOKEN_URL = "https://quantapi.51ifind.com/api/v1/get_access_token"
BASIC_DATA_URL = "https://quantapi.51ifind.com/api/v1/basic_data_service"

# 同花顺 thscode：6 位数字 + .SH/.SZ/.BJ（过滤行情 CSV 里的页脚等非代码行）
THSCODE_RE = re.compile(r"^\d{6}\.(SH|SZ|BJ)$", re.I)

# 与 ths_merge_quotes_basic.py 相同；也可用环境变量 IFIND_REFRESH_TOKEN 覆盖
DEFAULT_REFRESH_TOKEN = os.environ.get("IFIND_REFRESH_TOKEN", "")

# (api_indicator, csv列名, indiparams构建函数)
INDICATORS: Tuple[Tuple[str, str, Callable[[str, str], List[str]]], ...] = (
    ("ths_main_businuess_stock", "主营业务", lambda qd, _lvl: [qd]),
    ("ths_stock_short_name_stock", "股票简称", lambda _qd, _lvl: []),
    ("ths_mo_product_name_stock", "主营产品名称", lambda _qd, _lvl: []),
    ("ths_the_hrfg_industry_stock", "所属同花顺全球行业", lambda qd, lvl: [lvl, qd]),
)


def is_valid_thscode(code: str) -> bool:
    return bool(code and THSCODE_RE.match(code.strip()))


def filter_valid_codes(codes: Iterable[str]) -> tuple[List[str], List[str]]:
    """返回 (合法代码列表, 被跳过的非法项)。"""
    valid: list[str] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for raw in codes:
        c = str(raw).strip()
        if not c:
            continue
        if not is_valid_thscode(c):
            skipped.append(c)
            continue
        key = c.upper()
        if key in seen:
            continue
        seen.add(key)
        valid.append(key)
    return sorted(valid), skipped


def build_indipara(query_date: str, industry_level: str) -> list[dict]:
    return [
        {"indicator": api_key, "indiparams": params_fn(query_date, industry_level)}
        for api_key, _cn, params_fn in INDICATORS
    ]


def get_access_token(refresh_token: str) -> str:
    headers = {"Content-Type": "application/json", "refresh_token": refresh_token}
    resp = requests.post(GET_ACCESS_TOKEN_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    data = json.loads(resp.content)
    if data.get("errorcode", 0) != 0:
        raise RuntimeError(f"get_access_token 失败: {data.get('errmsg', data)}")
    return data["data"]["access_token"]


def _cell_to_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        parts = [_cell_to_str(v) for v in value if v is not None and str(v).strip()]
        return "；".join(parts)
    return str(value).strip()


def fetch_main_business_batch(
    codes: str,
    query_date: str,
    headers: dict,
    *,
    industry_level: str = "1",
) -> pd.DataFrame:
    """单次请求一批 codes，返回标准化 DataFrame。"""
    payload = {
        "codes": codes,
        "indipara": build_indipara(query_date, industry_level),
    }
    resp = requests.post(BASIC_DATA_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    data = json.loads(resp.content)
    if data.get("errorcode", 0) != 0:
        raise RuntimeError(
            f"basic_data_service 失败 (errorcode={data.get('errorcode')}): "
            f"{data.get('errmsg', data)}"
        )

    tables = data.get("tables") or []
    rows: list[dict[str, str]] = []
    for item in tables:
        thscode = item.get("thscode", "")
        table = item.get("table") or {}
        row = {"代码": thscode, "查询日期": query_date}
        for api_key, cn_name, _ in INDICATORS:
            row[cn_name] = _cell_to_str(table.get(api_key))
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["代码", "查询日期"] + [cn for _, cn, _ in INDICATORS])
    return pd.DataFrame(rows)


def load_codes_from_market_csv(path: Path) -> List[str]:
    """从 iFinD_stock_tol.csv 的「代码」列去重读取股票列表。"""
    if not path.is_file():
        raise FileNotFoundError(f"行情文件不存在: {path}")
    raw: list[str] = []
    for chunk in pd.read_csv(path, usecols=["代码"], chunksize=200_000, low_memory=False):
        raw.extend(chunk["代码"].dropna().astype(str).str.strip().tolist())
    valid, skipped = filter_valid_codes(raw)
    skipped_unique = list(dict.fromkeys(skipped))
    if skipped_unique:
        print(
            f"  已从 {path.name} 跳过 {len(skipped_unique)} 种非股票代码"
            f"（共 {len(skipped)} 行）: {skipped_unique[:5]}"
        )
    return valid


def load_codes_from_file(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    parts: list[str] = []
    for line in text.replace("\n", ",").split(","):
        code = line.strip()
        if code:
            parts.append(code)
    return parts


def chunked(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _fetch_batch_with_fallback(
    batch: List[str],
    query_date: str,
    headers: dict,
    *,
    industry_level: str,
    batch_no: int,
) -> pd.DataFrame:
    """整批请求；失败则逐只重试并跳过仍失败的代码。"""
    codes_str = ",".join(batch)
    try:
        return fetch_main_business_batch(
            codes_str, query_date, headers, industry_level=industry_level
        )
    except RuntimeError as e:
        print(f"  批次 {batch_no} 整批失败，改为逐只重试: {e}")
    parts: list[pd.DataFrame] = []
    for code in batch:
        try:
            parts.append(
                fetch_main_business_batch(
                    code, query_date, headers, industry_level=industry_level
                )
            )
        except RuntimeError as e2:
            print(f"    跳过 {code}: {e2}")
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def fetch_all(
    code_list: List[str],
    query_date: str,
    headers: dict,
    *,
    industry_level: str = "1",
    batch_size: int = 50,
    sleep_sec: float = 0.3,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    total_batches = (len(code_list) + batch_size - 1) // batch_size
    for i, batch in enumerate(chunked(code_list, batch_size), 1):
        print(f"  批次 {i}/{total_batches}: {len(batch)} 只股票...")
        df_part = _fetch_batch_with_fallback(
            batch,
            query_date,
            headers,
            industry_level=industry_level,
            batch_no=i,
        )
        if len(df_part):
            frames.append(df_part)
        if sleep_sec > 0 and i < total_batches:
            time.sleep(sleep_sec)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["代码"], keep="last")
    return out


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="拉取 iFinD 股票主营业务等信息并保存 CSV")
    p.add_argument(
        "--codes",
        default="",
        help="逗号分隔股票代码，如 601138.SH,600519.SH；为空则从 --market-csv 读取",
    )
    p.add_argument(
        "--codes-file",
        default="",
        help="每行或逗号分隔的代码列表文件",
    )
    p.add_argument(
        "--market-csv",
        default=str(root / "data" / "iFinD_stock_tol.csv"),
        help="默认股票池来源（取「代码」列去重）",
    )
    p.add_argument(
        "--query-date",
        default=date.today().strftime("%Y-%m-%d"),
        help="查询日期（主营业务、同花顺全球行业等，默认今天）",
    )
    p.add_argument(
        "--industry-level",
        default="1",
        help="ths_the_hrfg_industry_stock 行业层级参数（默认 1，与 iFinD 文档一致）",
    )
    p.add_argument(
        "--output",
        default=str(root / "data" / "stock_main_business.csv"),
        help="输出 CSV 路径",
    )
    p.add_argument("--batch-size", type=int, default=50, help="每批请求的股票数量")
    p.add_argument("--sleep", type=float, default=0.3, help="批次间隔秒数，减轻限流")
    p.add_argument(
        "--refresh-token",
        default=os.environ.get("IFIND_REFRESH_TOKEN", DEFAULT_REFRESH_TOKEN),
        help="iFinD refresh_token；也可用环境变量 IFIND_REFRESH_TOKEN",
    )
    return p.parse_args()


def resolve_code_list(args: argparse.Namespace) -> List[str]:
    if args.codes.strip():
        raw = [c.strip() for c in args.codes.split(",") if c.strip()]
    elif args.codes_file.strip():
        raw = load_codes_from_file(Path(args.codes_file))
    else:
        return load_codes_from_market_csv(Path(args.market_csv))
    valid, skipped = filter_valid_codes(raw)
    skipped_unique = list(dict.fromkeys(skipped))
    if skipped_unique:
        print(f"  已跳过非股票代码: {skipped_unique[:5]}")
    return valid


def main() -> int:
    args = parse_args()
    code_list = resolve_code_list(args)
    if not code_list:
        print("错误: 未找到任何股票代码", file=sys.stderr)
        return 1

    print(
        f"共 {len(code_list)} 只股票，查询日期 {args.query_date}，"
        f"行业层级 {args.industry_level}"
    )
    print("获取 access_token...")
    access_token = get_access_token(args.refresh_token)
    headers = {"Content-Type": "application/json", "access_token": access_token}

    print("拉取主营业务数据...")
    df = fetch_all(
        code_list,
        args.query_date,
        headers,
        industry_level=args.industry_level,
        batch_size=max(1, args.batch_size),
        sleep_sec=max(0.0, args.sleep),
    )

    col_order = [
        "代码",
        "股票简称",
        "主营业务",
        "主营产品名称",
        "所属同花顺全球行业",
        "查询日期",
    ]
    df = df[[c for c in col_order if c in df.columns]]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"已保存 {len(df)} 行 -> {out_path}")
    if len(df):
        print(df.head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
