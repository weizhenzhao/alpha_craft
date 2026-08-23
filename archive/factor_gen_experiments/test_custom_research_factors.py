import numpy as np
import pandas as pd

from factor_gen.custom_research_factors import (
    compute_apb,
    compute_cgo,
    compute_low_amplitude_momentum,
    compute_residual_factors,
    normalize_turnover,
)
from factor_gen.validate_apb_factor import attribution, select_top_decile


def test_turnover_normalization():
    values = pd.Series([0.5, 1.3, np.nan])
    actual = normalize_turnover(values).to_numpy()
    assert np.allclose(actual, np.array([0.005, 0.013, np.nan]), equal_nan=True)


def test_apb_direction():
    price = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
    low_volume = pd.Series([1.0, 1.0, 1.0, 1.0, 100.0])
    high_volume = pd.Series([100.0, 1.0, 1.0, 1.0, 1.0])
    equal_volume = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0])

    low_price_apb = compute_apb(price, low_volume, smooth_window=1).iloc[-1]
    high_price_apb = compute_apb(price, high_volume, smooth_window=1).iloc[-1]
    equal_apb = compute_apb(price, equal_volume, smooth_window=1).iloc[-1]

    assert low_price_apb < 0 < high_price_apb
    assert abs(equal_apb) < 1e-12
    assert compute_apb(price, low_volume, smooth_window=1).iloc[:4].isna().all()


def test_low_amplitude_momentum_selects_low_vol_days():
    n = 160
    close = pd.Series(np.linspace(10.0, 20.0, n))
    low_amp_high = pd.Series(close + 0.10)
    low_amp_low = pd.Series(close - 0.10)
    factor = compute_low_amplitude_momentum(close, low_amp_high, low_amp_low)
    assert factor.iloc[: n - 1].isna().all()
    assert np.isfinite(factor.iloc[-1])
    assert factor.iloc[-1] > 0


def test_residual_factors_remove_market_return():
    # The residual shock itself needs a 120-day beta window; residual momentum
    # then accumulates 120 of those shocks.
    n = 280
    market = pd.Series(np.sin(np.linspace(0, 12, n)) * 0.01)
    stock = market * 1.2 + 0.001
    momentum, ivol = compute_residual_factors(stock, market)
    assert abs(momentum.iloc[-1]) < 1e-10
    assert abs(ivol.iloc[-1]) < 1e-10
    assert momentum.iloc[:238].isna().all()


def test_cgo_missing_turnover_keeps_cost():
    price = pd.Series([10.0, 10.0, 12.0, 13.0])
    turnover = pd.Series([0.5, np.nan, 0.0, 0.1])
    cgo = compute_cgo(price, turnover)
    assert abs(cgo.iloc[0]) < 1e-12
    # Missing turnover adds no new cost and leaves the reference price at 10.
    assert abs(cgo.iloc[1]) < 1e-12
    assert abs(cgo.iloc[2] - (12.0 - 10.0) / 12.0) < 1e-12
    assert np.isfinite(cgo.iloc[3])


def test_top_decile_and_attribution_decomposition():
    frame = pd.DataFrame(
        {
            "bucket": ["a", "a", "b", "b", "b", "b", "b", "b", "b", "b"],
            "future_return_5d": [0.1, -0.1, 0.02, 0.03, 0.04, -0.01, 0.00, 0.01, 0.02, 0.03],
        },
        index=range(10, 20),
    )
    selected = pd.Series(False, index=frame.index)
    selected.loc[[10, 11, 12]] = True
    top = select_top_decile(frame, "future_return_5d")
    assert int(top.sum()) == 1

    allocation, selection = attribution(frame, selected, "bucket")
    excess = float(frame.loc[selected, "future_return_5d"].mean() - frame["future_return_5d"].mean())
    assert abs((allocation + selection) - excess) < 1e-12
