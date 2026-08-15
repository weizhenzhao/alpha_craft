"""
因子链路中证800个股日频 panel（默认 jq csi800_jq_stock_daily.csv）。

替代 data/getMktEqud_iFinD_all.csv；可通过 STOCK_DATA_SOURCE=ifind 回退。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "data_daily"))

from jq_common import (  # noqa: E402
    IFIND_STOCK_DAILY_CSV,
    JQ_STOCK_DAILY_CSV,
    resolve_stock_data_path,
)

__all__ = [
    "JQ_STOCK_DAILY_CSV",
    "IFIND_STOCK_DAILY_CSV",
    "stock_data_path",
    "ifind_stock_data_path",
    "resolve_stock_data_path",
]


def stock_data_path(base_dir: str | None = None, source: str | None = None, universe: str | None = None) -> str:
    """默认 jq csv；base_dir 保留兼容签名（路径固定于 data/）。

    universe: csi800（默认，读 ALPHA_UNIVERSE 环境变量）| csi300 | csi500。
    """
    _ = base_dir
    return str(resolve_stock_data_path(source=source, universe=universe))


ifind_stock_data_path = stock_data_path
