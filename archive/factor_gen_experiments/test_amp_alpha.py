#!/usr/bin/env python3
"""Regression tests for the AMP production alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_gen.amp_alpha import AMP_EXPRESSION, compute_amp_alpha, compute_amp_alpha_wide


def _stock_panel(days: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=days)
    codes = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    n = days * len(codes)
    rng = np.random.default_rng(19)
    close = np.cumprod(1 + rng.normal(0, 0.01, (days, len(codes))), axis=0) * 10
    high = close * (1 + rng.uniform(0, 0.02, close.shape))
    low = close * (1 - rng.uniform(0, 0.02, close.shape))
    return pd.DataFrame(
        {
            "dt": np.repeat(dates, len(codes)),
            "代码": np.tile(codes, days),
            "最高价(元)": high.ravel(),
            "最低价(元)": low.ravel(),
            "收盘价(元)": close.ravel(),
            "涨跌幅(%)": rng.normal(0, 1.0, close.shape).ravel(),
            "成交量(万股)": rng.uniform(1, 20, close.shape).ravel(),
            "换手率(%)": rng.uniform(0.1, 2.0, close.shape).ravel(),
        }
    )


def test_amp_target_uses_lookback_without_future_data():
    stock = _stock_panel()
    target_date = stock["dt"].max()
    before = compute_amp_alpha(stock, target_dates=[target_date])
    changed = stock.copy()
    changed.loc[changed["dt"] > target_date, "最高价(元)"] *= 2.0
    changed.loc[changed["dt"] > target_date, "最低价(元)"] *= 3.0
    after = compute_amp_alpha(changed, target_dates=[target_date])
    assert set(before["dt"]) == {target_date}
    assert before[AMP_EXPRESSION].notna().all()
    pd.testing.assert_frame_equal(before, after)


def test_amp_target_matches_full_history():
    stock = _stock_panel()
    full = compute_amp_alpha(stock)
    target = compute_amp_alpha(stock, target_dates=[stock["dt"].max()])
    merged = full.merge(target, on=["dt", "代码"], suffixes=("_full", "_target"))
    diff = (merged[f"{AMP_EXPRESSION}_full"] - merged[f"{AMP_EXPRESSION}_target"]).abs()
    assert len(merged) == len(target)
    assert np.nanmax(diff.to_numpy()) < 1e-12


def test_amp_suspension_invalidates_current_and_next_day():
    stock = _stock_panel(days=40)
    code = "000001.XSHE"
    suspended = stock.index[(stock["代码"] == code) & (stock["dt"] == stock["dt"].unique()[25])][0]
    stock.loc[suspended, "成交量(万股)"] = 0.0
    values = compute_amp_alpha(stock)
    grouped = values[values["代码"] == code].reset_index(drop=True)
    assert grouped.iloc[25][AMP_EXPRESSION] != grouped.iloc[25][AMP_EXPRESSION]
    assert grouped.iloc[26][AMP_EXPRESSION] != grouped.iloc[26][AMP_EXPRESSION]


def test_amp_one_word_limit_is_not_a_valid_observation():
    stock = _stock_panel(days=40)
    code = "000001.XSHE"
    row = stock.index[(stock["代码"] == code) & (stock["dt"] == stock["dt"].unique()[25])][0]
    price = stock.loc[row, "收盘价(元)"]
    stock.loc[row, "最高价(元)"] = price
    stock.loc[row, "最低价(元)"] = price
    stock.loc[row, "涨跌幅(%)"] = 10.0
    values = compute_amp_alpha(stock)
    grouped = values[values["代码"] == code].reset_index(drop=True)
    assert grouped.iloc[25][AMP_EXPRESSION] != grouped.iloc[25][AMP_EXPRESSION]
    assert grouped.iloc[26][AMP_EXPRESSION] != grouped.iloc[26][AMP_EXPRESSION]


def test_amp_missing_stock_market_day_invalidates_next_signal():
    stock = _stock_panel(days=40)
    code = "000001.XSHE"
    missing_date = stock["dt"].unique()[25]
    stock = stock.drop(stock.index[(stock["代码"] == code) & (stock["dt"] == missing_date)])
    values = compute_amp_alpha(stock)
    next_date = stock["dt"].unique()[26]
    row = values[(values["代码"] == code) & (values["dt"] == next_date)]
    assert len(row) == 1
    assert row.iloc[0][AMP_EXPRESSION] != row.iloc[0][AMP_EXPRESSION]


def test_amp_wide_output_matches_alpha_csv_format():
    stock = _stock_panel()
    wide = compute_amp_alpha_wide(stock)
    assert wide.index.name == "date"
    assert wide.columns.name is None
    assert wide.iloc[:10].isna().all().all()
    assert wide.iloc[10:].notna().any().all()
