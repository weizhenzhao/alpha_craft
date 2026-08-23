#!/usr/bin/env python3
"""CSV 增量追加工具：优先只追加一行，必要时回退全量重排。"""

from __future__ import annotations

import os

import pandas as pd


def _get_last_line_start_position(csv_path: str) -> int:
    """返回文件最后一行（非空）起始字节的 position。空文件返回 0。"""
    with open(csv_path, "rb") as f:
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        if file_size == 0:
            return 0

        # 跳过末尾空行
        pos = file_size - 1
        while pos >= 0:
            f.seek(pos)
            b = f.read(1)
            if b != b"\n":
                break
            pos -= 1

        # 找到最后一行开始前的换行
        while pos >= 0:
            f.seek(pos)
            b = f.read(1)
            if b == b"\n":
                return pos + 1
            pos -= 1

        return 0


def _truncate_last_line(csv_path: str) -> None:
    """截断文件最后一行（不含其换行）。调用前需确保最后一行是数据行而非表头。"""
    start_pos = _get_last_line_start_position(csv_path)
    with open(csv_path, "rb+") as f:
        f.seek(start_pos)
        f.truncate()


def _read_header_and_last_date(csv_path: str) -> tuple[list, str]:
    """一次性打开文件，读取表头列名和最后一行日期，减少 I/O 次数。"""
    with open(csv_path, "rb") as f:
        header_line = f.readline()
        header = header_line.decode("utf-8-sig", errors="ignore").strip().split(",")
        existing_columns = header[1:] if len(header) > 1 else []

        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        if file_size == 0:
            return existing_columns, ""

        pos = file_size - 1
        chunk = bytearray()
        while pos >= 0:
            f.seek(pos)
            b = f.read(1)
            if b == b"\n" and chunk:
                break
            if b != b"\n":
                chunk.extend(b)
            pos -= 1

        last_line = chunk[::-1].decode("utf-8-sig", errors="ignore").strip()
        last_date_str = last_line.split(",", 1)[0].strip() if last_line else ""
        return existing_columns, last_date_str


def append_row_to_csv_incremental(
    csv_path: str,
    new_row: pd.DataFrame,
    fill_value: str = "",
    overwrite: bool = False,
) -> str:
    """
    追加一行到 CSV，返回动作：
    - "created": 文件不存在，新建
    - "appended": 快速增量追加
    - "skipped_duplicate": 日期重复且未指定 overwrite，跳过
    - "overwritten": 最后一行日期相同，截断后重写（overwrite=True）
    - "fallback_rewrite": 回补/乱序日期，回退全量读写并重排
    """
    new_row = new_row.copy()
    new_date_ts = pd.Timestamp(new_row.index[0])
    new_date_str = new_date_ts.strftime("%Y-%m-%d")

    if not os.path.exists(csv_path):
        new_row.index = pd.to_datetime(new_row.index).strftime("%Y-%m-%d")
        new_row.to_csv(csv_path)
        return "created"

    existing_columns, last_date_str = _read_header_and_last_date(csv_path)

    if last_date_str == new_date_str:
        if not overwrite:
            return "skipped_duplicate"
        # 快速路径：截断最后一行再追加（避免全量读写整个 CSV）
        _truncate_last_line(csv_path)
        new_row = new_row.reindex(columns=existing_columns, fill_value=fill_value)
        new_row.index = pd.to_datetime(new_row.index).strftime("%Y-%m-%d")
        new_row.to_csv(csv_path, mode="a", header=False)
        return "overwritten"

    should_fallback = False
    if last_date_str:
        try:
            last_date_ts = pd.Timestamp(last_date_str)
            # 回补/乱序日期走全量逻辑，保证排序和幂等
            if new_date_ts <= last_date_ts:
                should_fallback = True
        except Exception:
            should_fallback = True

    if should_fallback:
        existing = pd.read_csv(csv_path, index_col=0)
        existing.index = pd.to_datetime(existing.index)
        if new_date_ts in existing.index:
            if not overwrite:
                return "skipped_duplicate"
            existing = existing[existing.index != new_date_ts]
        new_row = new_row.reindex(columns=existing.columns, fill_value=fill_value)
        existing = pd.concat([existing, new_row]).sort_index()
        existing.to_csv(csv_path)
        return "fallback_rewrite"

    new_row = new_row.reindex(columns=existing_columns, fill_value=fill_value)
    new_row.index = pd.to_datetime(new_row.index).strftime("%Y-%m-%d")
    new_row.to_csv(csv_path, mode="a", header=False)
    return "appended"
