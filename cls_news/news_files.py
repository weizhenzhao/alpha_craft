"""财联社原始新闻 CSV 文件枚举与按日期过滤。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from cls_news.paths import RAW_DIR

_DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")


def iter_cls_files(cls_dir: Path | None = None, cls_file: Path | None = None) -> List[Path]:
    if cls_file is not None:
        return [cls_file]
    root = cls_dir or RAW_DIR
    return sorted(root.glob("cls_telegraph_*.csv"))


def filter_cls_files_by_date(
    files: List[Path],
    start_date: str | None = None,
    end_date: str | None = None,
) -> List[Path]:
    """按文件名中的 YYYY-MM-DD 过滤 cls 原始新闻文件。"""
    if not start_date and not end_date:
        return files
    lo = pd.Timestamp(start_date) if start_date else None
    hi = pd.Timestamp(end_date) if end_date else None
    out: List[Path] = []
    for fp in files:
        m = _DATE_IN_NAME.search(fp.name)
        if not m:
            out.append(fp)
            continue
        d = pd.Timestamp(m.group(1))
        if lo is not None and d < lo:
            continue
        if hi is not None and d > hi:
            continue
        out.append(fp)
    return out


def files_date_range(files: List[Path]) -> Tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """从 cls 文件名里解析出最早/最晚日期。"""
    dates = []
    for fp in files:
        m = _DATE_IN_NAME.search(fp.name)
        if m:
            dates.append(pd.Timestamp(m.group(1)))
    if not dates:
        return None, None
    return min(dates), max(dates)
