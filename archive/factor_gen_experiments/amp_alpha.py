#!/usr/bin/env python3
"""Shared AMP_IDEAL_20_LAM6 alpha for training and incremental updates."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .custom_research_factors_batch2 import (
        compute_amplitude_state_factors,
        detect_market_events,
        normalize_percentage,
    )
except ImportError:
    from custom_research_factors_batch2 import (
        compute_amplitude_state_factors,
        detect_market_events,
        normalize_percentage,
    )


AMP_ALPHA_NAME = "alpha209"
AMP_EXPRESSION = "AMP_IDEAL_20_LAM6"
AMP_SOURCE_EXPRESSION = "amp_ideal_20_lam6"
AMP_LOOKBACK_DAYS = 60
AMP_WINDOW = 20
AMP_MIN_OBS = 10
AMP_THRESHOLD = 0.6


def _prepare_amp_stock(stock: pd.DataFrame) -> pd.DataFrame:
    required = {
        "dt",
        "代码",
        "最高价(元)",
        "最低价(元)",
        "收盘价(元)",
        "涨跌幅(%)",
        "成交量(万股)",
        "换手率(%)",
    }
    missing = required - set(stock.columns)
    if missing:
        raise ValueError(f"AMP 行情缺少字段: {sorted(missing)}")

    data = stock.copy()
    data["dt"] = pd.to_datetime(data["dt"], errors="coerce").dt.normalize()
    data["代码"] = data["代码"].astype(str).str.strip()
    data = data.dropna(subset=["dt", "代码"])
    for col in required - {"dt", "代码"}:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["_amp_pct_return"] = normalize_percentage(data["涨跌幅(%)"])
    return data.sort_values(["代码", "dt"], kind="stable")


def _compute_amp_values(stock: pd.DataFrame) -> pd.DataFrame:
    """Compute AMP values on a stock panel containing a shared market calendar."""
    events = detect_market_events(
        stock,
        return_col="_amp_pct_return",
        high_col="最高价(元)",
        low_col="最低价(元)",
        close_col="收盘价(元)",
        volume_col="成交量(万股)",
        turnover_col="换手率(%)",
    )
    stock = stock.drop(columns=list(events.columns), errors="ignore")
    stock = pd.concat([stock, events], axis=1)
    market_dates = pd.DatetimeIndex(sorted(stock["dt"].dropna().unique()))

    values = pd.Series(np.nan, index=stock.index, dtype=float)
    for _, group in stock.groupby("代码", sort=False):
        dates = pd.DatetimeIndex(group["dt"])
        indexed = group.set_index(dates)
        close = indexed["收盘价(元)"].reindex(market_dates)
        high = indexed["最高价(元)"].reindex(market_dates)
        low = indexed["最低价(元)"].reindex(market_dates)
        valid = indexed["amplitude_base_valid"].reindex(
            market_dates, fill_value=False
        )
        amp = compute_amplitude_state_factors(
            close,
            high,
            low,
            valid,
            window=AMP_WINDOW,
            min_obs=AMP_MIN_OBS,
            thresholds=(AMP_THRESHOLD,),
        )
        values.loc[group.index] = amp[AMP_SOURCE_EXPRESSION].reindex(dates).to_numpy()
    return values


def compute_amp_alpha(
    stock: pd.DataFrame,
    *,
    target_dates: list[pd.Timestamp | str] | None = None,
    lookback_days: int = AMP_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Compute AMP and return long-form rows indexed like stock.

    In target-date mode, each signal is rebuilt from only the target day plus
    preceding market dates. The calendar is inferred from all stocks in the
    supplied panel so a stock-specific missing row remains an unavailable day.
    """
    minimum_lookback = AMP_WINDOW + 1
    if lookback_days < minimum_lookback:
        raise ValueError(f"AMP 增量回看窗口至少需要 {minimum_lookback} 个交易日")

    data = _prepare_amp_stock(stock)
    if target_dates is None:
        values = _compute_amp_values(data)
        out = data[["dt", "代码"]].copy()
        out[AMP_EXPRESSION] = values.reindex(out.index).values
        return out

    normalized_targets = sorted(
        {
            pd.Timestamp(d).normalize()
            for d in target_dates
            if pd.Timestamp(d) is not pd.NaT
        }
    )
    market_dates = pd.DatetimeIndex(sorted(data["dt"].dropna().unique()))
    pieces: list[pd.DataFrame] = []
    for target in normalized_targets:
        eligible = market_dates[market_dates <= target]
        if eligible.empty or eligible[-1] != target:
            raise ValueError(f"AMP 目标日不在行情数据中: {target.date()}")
        start = eligible[-(lookback_days + 1)]
        panel = data[(data["dt"] >= start) & (data["dt"] <= target)].copy()
        target_values = _compute_amp_values(panel)
        target_rows = panel[panel["dt"] == target][["dt", "代码"]].copy()
        target_rows[AMP_EXPRESSION] = target_values.reindex(target_rows.index).values
        pieces.append(target_rows)
    if not pieces:
        return pd.DataFrame(columns=["dt", "代码", AMP_EXPRESSION])
    return pd.concat(pieces, ignore_index=True)


def merge_amp_values(
    meta: pd.DataFrame,
    amp_rows: pd.DataFrame,
    value_col: str = AMP_EXPRESSION,
) -> pd.Series:
    """Merge long AMP values onto meta rows without changing row order."""
    if not {"dt", "代码"}.issubset(meta.columns):
        raise ValueError("AMP merge metadata must contain dt and 代码")
    left = meta[["dt", "代码"]].copy()
    left["_row_id"] = np.arange(len(left), dtype=int)
    left["dt"] = pd.to_datetime(left["dt"]).dt.normalize()
    left["代码"] = left["代码"].astype(str)
    right = amp_rows[["dt", "代码", value_col]].copy()
    right["dt"] = pd.to_datetime(right["dt"]).dt.normalize()
    right["代码"] = right["代码"].astype(str)
    merged = left.merge(right, on=["dt", "代码"], how="left", validate="one_to_one")
    return merged.sort_values("_row_id")[value_col].reset_index(drop=True)


def compute_amp_alpha_wide(
    stock: pd.DataFrame,
    *,
    target_dates: list[pd.Timestamp | str] | None = None,
    lookback_days: int = AMP_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Return the Alpha191-compatible wide CSV format for alpha209."""
    rows = compute_amp_alpha(
        stock, target_dates=target_dates, lookback_days=lookback_days
    )
    wide = rows.pivot(index="dt", columns="代码", values=AMP_EXPRESSION).sort_index()
    wide.index.name = "date"
    wide.columns.name = None
    return wide
