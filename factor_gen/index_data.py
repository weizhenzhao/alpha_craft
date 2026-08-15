"""
因子链路中证800指数数据（默认 jq csi800_jq_index_daily.csv）。

替代 data/中证800(000906.SH)-历史价格.xlsx；可通过 INDEX_DATA_SOURCE=ifind 回退。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "data_daily"))

from jq_common import (  # noqa: E402
    IFIND_INDEX_XLSX,
    JQ_INDEX_DAILY_CSV,
    load_index_benchmark_df,
    load_index_data,
    load_index_pct,
    resolve_index_data_path,
)

__all__ = [
    "JQ_INDEX_DAILY_CSV",
    "IFIND_INDEX_XLSX",
    "index_data_path",
    "index_excel_path",
    "load_index_data",
    "load_index_pct",
    "load_index_benchmark_df",
    "resolve_index_data_path",
]


def index_data_path(base_dir: str | None = None, source: str | None = None, universe: str | None = None) -> str:
    """默认 jq csv；base_dir 保留兼容签名（路径固定于 data/）。

    universe: csi800（默认，读 ALPHA_UNIVERSE 环境变量）| csi300 | csi500。
    """
    _ = base_dir
    return str(resolve_index_data_path(source=source, universe=universe))


# 旧名 alias
index_excel_path = index_data_path
