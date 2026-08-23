#!/usr/bin/env python3
"""Regression tests for the coin-team alpha210 factor."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA_OLD = os.path.join(BASE_DIR, "Alpha_old")
if ALPHA_OLD not in sys.path:
    sys.path.insert(0, ALPHA_OLD)

from alphas191 import Alphas191  # noqa: E402


def _panel(days: int = 120, seed: int = 7) -> dict:
    dates = pd.bdate_range("2025-01-01", periods=days)
    codes = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    rng = np.random.default_rng(seed)
    close = np.cumprod(1 + rng.normal(0, 0.012, (days, len(codes))), axis=0) * 10
    open_ = close * (1 + rng.normal(0, 0.004, close.shape))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = rng.uniform(1e5, 5e5, close.shape)
    amount = volume * close
    panels = {}
    for key, mat in [
        ("open", open_),
        ("close", close),
        ("high", high),
        ("low", low),
        ("volume", volume),
    ]:
        panels[key] = pd.DataFrame(mat, index=dates, columns=codes)
    panels["vwap"] = (amount / volume).reshape(days, -1)
    panels["vwap"] = pd.DataFrame(panels["vwap"], index=dates, columns=codes)
    panels["amount"] = pd.DataFrame(amount, index=dates, columns=codes)
    panels["pctChg"] = panels["close"].pct_change()
    panels["turnover"] = pd.DataFrame(
        rng.uniform(0.2, 2.0, close.shape), index=dates, columns=codes
    )
    panels["benchmark_open"] = pd.Series(rng.normal(4000, 10, days), index=dates)
    panels["benchmark_close"] = pd.Series(rng.normal(4000, 10, days), index=dates)
    return panels


def test_alpha210_matches_reference_implementation():
    stock = Alphas191(_panel())
    factor = stock.alpha210()

    df = _panel()
    close, open_, turnover = df["close"], df["open"], df["turnover"]
    interday = close.pct_change(fill_method=None)
    intraday = close / open_ - 1
    overnight = open_ / close.shift(1) - 1
    dturn = turnover - turnover.shift(1)
    cross_dturn = dturn.mean(axis=1).values[:, None]

    def _revise(ret):
        std = ret.rolling(20, min_periods=20).std()
        avg = ret.rolling(20, min_periods=20).mean()
        vol_reverse = avg * np.sign(std.mean(axis=1).values[:, None] - std.values)
        turn_reverse = (ret * np.sign(cross_dturn - dturn.values)).rolling(
            20, min_periods=20
        ).mean()
        return 0.5 * (vol_reverse + turn_reverse)

    expected = _revise(interday) + _revise(intraday) + _revise(overnight)
    pd.testing.assert_frame_equal(factor, expected, check_dtype=False)


def test_alpha210_no_lookahead_beyond_available_history():
    stock = Alphas191(_panel())
    factor = stock.alpha210()
    # 因子在第 20 个交易日才开始有值（20 日滚动窗口）
    assert factor.iloc[18].isna().all()
    assert factor.iloc[21].notna().any()


def test_alpha210_uses_only_past_data():
    df = _panel()
    stock = Alphas191(df)
    before = stock.alpha210().copy()
    cutoff = df["close"].index[60]
    truncated = {k: v.loc[:cutoff] for k, v in df.items()}
    after = Alphas191(truncated).alpha210().loc[:cutoff]
    shared = before.loc[:cutoff]
    valid = shared.notna() & after.notna()
    assert valid.any().any()
    np.testing.assert_allclose(shared[valid], after[valid], atol=1e-12)
