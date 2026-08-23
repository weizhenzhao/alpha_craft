import numpy as np
import pandas as pd

from factor_gen.custom_research_factors_batch2 import (
    add_calendar_future_returns,
    causal_expanding_zscore,
    compute_amplitude_state_factors,
    compute_salience_weights,
    compute_vol_turn_regime,
    detect_market_events,
)


def test_limit_thresholds_use_board_and_date_rules():
    frame = pd.DataFrame(
        {
            "代码": ["300001.SZ", "300001.SZ", "688001.SH", "000001.SZ"],
            "dt": [
                "2020-08-23",
                "2020-08-24",
                "2020-08-24",
                "2020-08-24",
            ],
            "pct_return": [0.095, 0.199, 0.199, 0.099],
            "high": [11.0, 11.0, 11.0, 11.0],
            "low": [10.0, 10.0, 10.0, 10.0],
            "close": [10.5, 10.5, 10.5, 10.5],
            "volume": [1.0, 1.0, 1.0, 1.0],
            "turnover": [0.01, 0.01, 0.01, 0.01],
        }
    )
    events = detect_market_events(frame)
    assert not events.iloc[0]["limit_up"]
    assert events.iloc[1]["limit_up"]
    assert events.iloc[2]["limit_up"]
    assert events.iloc[3]["limit_up"]


def test_salience_weights_are_convex_and_cross_sectionally_normalized():
    values = np.linspace(0.1, 1.0, 10)
    sigma = pd.Series(np.tile(values, 2))
    dates = pd.Series([pd.Timestamp("2025-01-02")] * 10 + [pd.Timestamp("2025-01-03")] * 10)
    weights = compute_salience_weights(sigma, dates)
    daily_mean = weights.groupby(dates).mean()
    highest = weights.groupby(dates).max()
    assert np.allclose(daily_mean, 1.0)
    assert (highest > 1.0).all()
    assert weights.groupby(dates).apply(lambda x: x.iloc[-1]).max() > 1.0


def test_amplitude_price_state_selects_original_lambda_rank_threshold():
    n = 21
    close = pd.Series(np.r_[100.0, np.tile(np.arange(1.0, 11.0), 2)])
    amplitude = close / 1000.0
    high = close * (1.0 + amplitude / 2.0)
    low = close * (1.0 - amplitude / 2.0)
    valid = pd.Series([True] * n)
    factors = compute_amplitude_state_factors(close, high, low, valid, min_obs=10)

    # A day's state is its own percentile in the trailing window ending on that
    # day. The factor then averages amplitudes by those state labels over the
    # latest 20 days.
    day_rank = np.full(n, np.nan)
    for i in range(n):
        # The first warm-up row is not effective because the source rule also
        # removes the first row after an unavailable prior calendar day.
        window_positions = np.arange(max(0, i - 19), i + 1)
        window = close.iloc[window_positions[window_positions > 0]].to_numpy()
        if len(window) < 10:
            continue
        current = close.iloc[i]
        less = (window < current).sum()
        ties = (window == current).sum()
        day_rank[i] = (less + (ties + 1.0) / 2.0) / len(window)
    selected = np.arange(n) >= n - 20
    realized_amplitude = high / low - 1.0
    expected_high = realized_amplitude.iloc[selected][day_rank[selected] >= 0.2].mean()
    expected_low = realized_amplitude.iloc[selected][day_rank[selected] < 0.2].mean()
    assert abs(factors["amp_high_20_lam2"].iloc[-1] - expected_high) < 1e-12
    assert abs(factors["amp_low_20_lam2"].iloc[-1] - expected_low) < 1e-12
    assert abs(
        factors["amp_ideal_20_lam2"].iloc[-1] - (expected_high - expected_low)
    ) < 1e-12


def test_future_return_is_invalid_when_a_market_day_is_missing():
    calendar = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    frame = pd.DataFrame(
        {
            "代码": ["000001.SZ"] * 3,
            "dt": calendar[[0, 2, 3]],
            "close": [100.0, 120.0, 130.0],
            "path_available": [True, True, True],
        }
    )
    result = add_calendar_future_returns(frame, calendar, horizons=(1,))
    assert np.isnan(result.iloc[0]["future_return_1d"])
    assert abs(result.iloc[1]["future_return_1d"] - (130.0 / 120.0 - 1.0)) < 1e-12
    assert np.isnan(result.iloc[2]["future_return_1d"])


def test_regime_kernel_and_causal_standardization():
    n = 312
    dates = pd.bdate_range("2024-01-02", periods=n)
    index = pd.DataFrame(
        {
            "dt": dates,
            "close": np.linspace(100.0, 130.0, n),
            "index_return": np.sin(np.linspace(0, 20.0, n)) * 0.01,
        }
    )
    stock = pd.DataFrame(
        {
            "dt": np.repeat(dates, 2),
            "amount": np.linspace(100.0, 200.0, n * 2),
            "market_cap": np.full(n * 2, 10000.0),
        }
    )
    regime = compute_vol_turn_regime(index, stock)
    assert regime["vt_kernel_250"].iloc[-1] > 0
    assert np.isfinite(regime["vol_turn_heat_250"].iloc[-1])
    assert causal_expanding_zscore(pd.Series(np.arange(100.0))).iloc[:60].isna().all()
