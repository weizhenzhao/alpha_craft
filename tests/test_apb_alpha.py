#!/usr/bin/env python3
"""Regression tests for the APB production alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_gen.apb_alpha import compute_apb_alpha, compute_apb_alpha_wide


def _stock_panel(days: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=days)
    codes = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    n = days * len(codes)
    rng = np.random.default_rng(11)
    close = np.cumprod(1 + rng.normal(0, 0.01, (days, len(codes))), axis=0) * 10
    high = close * (1 + rng.uniform(0, 0.02, close.shape))
    low = close * (1 - rng.uniform(0, 0.02, close.shape))
    volume = rng.uniform(1, 20, close.shape)
    return pd.DataFrame(
        {
            "dt": np.repeat(dates, len(codes)),
            "代码": np.tile(codes, days),
            "最高价(元)": high.ravel(),
            "最低价(元)": low.ravel(),
            "收盘价(元)": close.ravel(),
            "成交量(万股)": volume.ravel(),
        }
    )


def test_apb_target_uses_lookback_without_future_data():
    stock = _stock_panel()
    target = compute_apb_alpha(stock, target_dates=[stock["dt"].max()])
    assert set(target["dt"]) == {stock["dt"].max()}
    assert target["APB_5d_mean20"].notna().all()


def test_apb_target_matches_full_history():
    stock = _stock_panel()
    full = compute_apb_alpha(stock)
    target = compute_apb_alpha(stock, target_dates=[stock["dt"].max()])
    merged = full.merge(target, on=["dt", "代码"], suffixes=("_full", "_target"))
    diff = (
        merged["APB_5d_mean20_full"] - merged["APB_5d_mean20_target"]
    ).abs()
    assert len(merged) == len(target)
    assert np.nanmax(diff.to_numpy()) < 1e-12


def test_apb_wide_output_matches_alpha_csv_format():
    stock = _stock_panel()
    wide = compute_apb_alpha_wide(stock)
    assert wide.index.name == "date"
    assert wide.columns.name is None
    assert wide.iloc[:23].isna().all().all()
    assert wide.iloc[23:].notna().all().all()
