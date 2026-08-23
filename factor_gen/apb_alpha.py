#!/usr/bin/env python3
"""Shared APB alpha calculation for training, incremental update, and validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .custom_research_factors import compute_apb
except ImportError:
    from custom_research_factors import compute_apb


APB_ALPHA_NAME = "alpha208"
APB_EXPRESSION = "APB_5d_mean20"
APB_LOOKBACK_DAYS = 60


def compute_apb_alpha(
    stock: pd.DataFrame,
    *,
    target_dates: list[pd.Timestamp | str] | None = None,
    lookback_days: int = APB_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Compute APB and return long-form rows indexed like stock.

    With target_dates, each date is computed from only that date plus the preceding
    market trading days. This mirrors the intended incremental path and avoids
    accidental use of data after the signal date.
    """
    required = {"dt", "代码", "最高价(元)", "最低价(元)", "收盘价(元)", "成交量(万股)"}
    missing = required - set(stock.columns)
    if missing:
        raise ValueError(f"APB 行情缺少字段: {sorted(missing)}")
    if lookback_days < 23:
        raise ValueError("APB 增量回看窗口至少需要 23 个交易日")

    data = stock.copy()
    data["dt"] = pd.to_datetime(data["dt"]).dt.normalize()
    data["代码"] = data["代码"].astype(str)
    data = data.sort_values(["代码", "dt"], kind="stable")

    def _compute_one(panel: pd.DataFrame) -> pd.Series:
        price = (
            pd.to_numeric(panel["最高价(元)"], errors="coerce")
            + pd.to_numeric(panel["最低价(元)"], errors="coerce")
            + pd.to_numeric(panel["收盘价(元)"], errors="coerce")
        ) / 3
        volume = pd.to_numeric(panel["成交量(万股)"], errors="coerce")
        return compute_apb(price, volume)

    if target_dates is None:
        values = data.groupby("代码", sort=False, group_keys=False).apply(_compute_one)
        out = data[["dt", "代码"]].copy()
        out[APB_EXPRESSION] = values.reindex(out.index).values
        return out

    normalized_targets = sorted(
        {pd.Timestamp(d).normalize() for d in target_dates if pd.Timestamp(d) is not pd.NaT}
    )
    market_dates = sorted(data["dt"].dropna().unique())
    pieces: list[pd.DataFrame] = []
    for target in normalized_targets:
        eligible = [d for d in market_dates if d <= target]
        if not eligible or eligible[-1] != target:
            raise ValueError(f"APB 目标日不在行情数据中: {target.date()}")
        start = eligible[-(lookback_days + 1)]
        panel = data[(data["dt"] >= start) & (data["dt"] <= target)].copy()
        target_values = (
            panel.groupby("代码", sort=False, group_keys=False).apply(_compute_one)
        )
        target_rows = panel[panel["dt"] == target][["dt", "代码"]].copy()
        target_rows[APB_EXPRESSION] = target_values.reindex(target_rows.index).values
        pieces.append(target_rows)
    if not pieces:
        return pd.DataFrame(columns=["dt", "代码", APB_EXPRESSION])
    return pd.concat(pieces, ignore_index=True)


def merge_apb_values(
    meta: pd.DataFrame,
    apb_rows: pd.DataFrame,
    value_col: str = APB_EXPRESSION,
) -> pd.Series:
    """Merge long APB values onto meta rows without changing row order."""
    if not {"dt", "代码"}.issubset(meta.columns):
        raise ValueError("APB merge metadata must contain dt and 代码")
    left = meta[["dt", "代码"]].copy()
    left["_row_id"] = np.arange(len(left), dtype=int)
    left["dt"] = pd.to_datetime(left["dt"]).dt.normalize()
    left["代码"] = left["代码"].astype(str)
    right = apb_rows[["dt", "代码", value_col]].copy()
    right["dt"] = pd.to_datetime(right["dt"]).dt.normalize()
    right["代码"] = right["代码"].astype(str)
    merged = left.merge(right, on=["dt", "代码"], how="left", validate="one_to_one")
    return merged.sort_values("_row_id")[value_col].reset_index(drop=True)


def compute_apb_alpha_wide(
    stock: pd.DataFrame,
    *,
    target_dates: list[pd.Timestamp | str] | None = None,
    lookback_days: int = APB_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Return the Alpha191-compatible wide CSV format for alpha208."""
    rows = compute_apb_alpha(
        stock, target_dates=target_dates, lookback_days=lookback_days
    )
    wide = rows.pivot(index="dt", columns="代码", values=APB_EXPRESSION).sort_index()
    wide.index.name = "date"
    wide.columns.name = None
    return wide
