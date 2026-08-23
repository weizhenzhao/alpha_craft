#!/usr/bin/env python3
"""Pure calculations for the second batch of research-report factors.

The implementations are intentionally explicit about tradability. Stock prices
in alpha_craft come from one forward-adjusted quote table, so price structure
uses that same basis while limit detection uses the provider's percentage
change. Missing market-calendar rows are treated as unavailable observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SALIENCE_FACTORS = ("str_salience_20",)
AMPLITUDE_THRESHOLDS = (0.2, 0.4, 0.6)
AMPLITUDE_FACTORS = tuple(
    f"{prefix}_20_lam{int(threshold * 10)}"
    for threshold in AMPLITUDE_THRESHOLDS
    for prefix in ("amp_high", "amp_low", "amp_ideal")
)
RESEARCH_FACTORS_BATCH2 = SALIENCE_FACTORS + AMPLITUDE_FACTORS
REGIME_FEATURES = (
    "market_vol_250",
    "market_turnover_250",
    "vt_kernel_250",
    "vol_turn_heat_250",
)


def normalize_percentage(values: pd.Series) -> pd.Series:
    """Convert a provider percentage field, such as 0.098 for 0.098%, to 0.00098."""
    return pd.to_numeric(values, errors="coerce") / 100.0


def limit_threshold_by_board(code: pd.Series, dt: pd.Series) -> np.ndarray:
    """Return date-aware daily price-limit thresholds as fractions."""
    code = code.astype(str).str.strip()
    dates = pd.to_datetime(dt, errors="coerce")
    star = code.str.startswith("688")
    gem = code.str.startswith(("300", "301"))
    bse = code.str.match(r"^[48]")

    threshold = np.full(len(code), 0.10, dtype=float)
    threshold[star.to_numpy()] = 0.20
    threshold[bse.to_numpy()] = 0.30
    gem_after_2020 = (gem & (dates >= pd.Timestamp("2020-08-24"))).to_numpy()
    threshold[gem_after_2020] = 0.20
    return threshold


def detect_market_events(
    stock: pd.DataFrame,
    *,
    code_col: str = "代码",
    date_col: str = "dt",
    return_col: str = "pct_return",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    turnover_col: str = "turnover",
) -> pd.DataFrame:
    """Identify suspension, limit events, and usable signal rows."""
    required = {
        code_col,
        date_col,
        return_col,
        high_col,
        low_col,
        close_col,
        volume_col,
        turnover_col,
    }
    missing = required - set(stock.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    threshold = limit_threshold_by_board(stock[code_col], stock[date_col])
    ret = pd.to_numeric(stock[return_col], errors="coerce")
    high = pd.to_numeric(stock[high_col], errors="coerce")
    low = pd.to_numeric(stock[low_col], errors="coerce")
    close = pd.to_numeric(stock[close_col], errors="coerce")
    volume = pd.to_numeric(stock[volume_col], errors="coerce")
    turnover = pd.to_numeric(stock[turnover_col], errors="coerce")

    finite_quote = (
        close.notna()
        & close.gt(0)
        & high.notna()
        & low.notna()
        & high.ge(low)
        & low.gt(0)
    )
    suspended = volume.isna() | volume.le(0) | turnover.isna() | turnover.le(0)
    # Provider data rounds 10%/20%/30% limits to slightly different precision.
    limit_up = ret.notna() & (ret >= threshold - 0.001)
    limit_down = ret.notna() & (ret <= -threshold + 0.001)
    one_word = finite_quote & ((high - low) <= np.maximum(1e-10, close * 1e-8))
    one_word_limit = one_word & (limit_up | limit_down)

    return pd.DataFrame(
        {
            "limit_up": limit_up.to_numpy(),
            "limit_down": limit_down.to_numpy(),
            "one_word_limit": one_word_limit.to_numpy(),
            "suspended": suspended.to_numpy(),
            "path_available": (finite_quote & ~suspended).to_numpy(),
            "signal_tradable": (
                finite_quote & ~suspended & ~limit_up & ~limit_down
            ).to_numpy(),
            "amplitude_base_valid": (
                finite_quote & ~suspended & ~one_word_limit
            ).to_numpy(),
        },
        index=stock.index,
    )


def compute_salience_sigma(
    stock_return: pd.Series, market_return: pd.Series
) -> pd.Series:
    """Compute the salience measure used by the original STR notebook."""
    stock = pd.to_numeric(stock_return, errors="coerce")
    market = pd.to_numeric(market_return, errors="coerce")
    numerator = (stock - market).abs()
    denominator = stock.abs() + market.abs() + 0.1
    return (numerator / denominator).replace([np.inf, -np.inf], np.nan)


def compute_salience_weights(
    sigma: pd.Series,
    dates: pd.Series,
    *,
    delta: float = 0.7,
    min_stocks: int = 10,
) -> pd.Series:
    """Compute cross-sectional rank weights, normalized to mean one each day."""
    sigma = pd.to_numeric(sigma, errors="coerce")
    rank = sigma.groupby(dates).rank(method="average", ascending=False)
    powers = np.power(float(delta), rank)
    denominator = powers.groupby(dates).transform("mean")
    counts = sigma.groupby(dates).transform("count")
    weights = powers / denominator.replace(0.0, np.nan)
    return weights.where(counts >= min_stocks).replace([np.inf, -np.inf], np.nan)


def _amplitude_components(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    valid: pd.Series,
    *,
    window: int,
    min_obs: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    close = pd.to_numeric(close, errors="coerce").astype(float)
    high = pd.to_numeric(high, errors="coerce").astype(float)
    low = pd.to_numeric(low, errors="coerce").astype(float)
    amplitude = ((high - low) / low).replace([np.inf, -np.inf], np.nan)
    base = pd.Series(valid).astype("boolean").fillna(False).astype(bool)

    # Preserve the source notebook's post-event exclusion. Requiring the prior
    # calendar row to be valid also removes the day after a suspension gap.
    effective = base & base.shift(1, fill_value=False)
    enough_obs = effective.rolling(window, min_periods=1).sum() >= min_obs
    rank = (
        close.where(effective)
        .rolling(window, min_periods=min_obs)
        .rank(pct=True, method="average")
    )
    return amplitude, rank.where(effective & enough_obs), effective


def compute_amplitude_state_factors(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    valid: pd.Series,
    *,
    window: int = 20,
    min_obs: int = 10,
    thresholds: tuple[float, ...] = AMPLITUDE_THRESHOLDS,
) -> pd.DataFrame:
    """Compute high/low close-state amplitudes for one stock-calendar series.

    In the source notebook lambda is the lower rank threshold, not the upper
    tail proportion. For example, lambda=0.2 selects ranks >= 20%, or the
    upper 80% of valid closes; lambda=0.6 selects the upper 40%.
    """
    amplitude, rank, effective = _amplitude_components(
        close, high, low, valid, window=window, min_obs=min_obs
    )
    out = {}
    for threshold in thresholds:
        suffix = int(threshold * 10)
        high_state = rank >= threshold
        low_state = rank < threshold
        high_mean = (
            amplitude.where(effective & high_state)
            .rolling(window, min_periods=1)
            .mean()
        )
        low_mean = (
            amplitude.where(effective & low_state)
            .rolling(window, min_periods=1)
            .mean()
        )
        out[f"amp_high_{window}_lam{suffix}"] = high_mean.where(rank.notna())
        out[f"amp_low_{window}_lam{suffix}"] = low_mean.where(rank.notna())
        out[f"amp_ideal_{window}_lam{suffix}"] = (high_mean - low_mean).where(
            rank.notna()
        )
    return pd.DataFrame(out)


def compute_custom_research_factors_batch2(
    stock: pd.DataFrame,
    index: pd.DataFrame,
    *,
    code_col: str = "代码",
    date_col: str = "dt",
    close_col: str = "close",
    high_col: str = "high",
    low_col: str = "low",
    return_col: str = "pct_return",
    volume_col: str = "volume",
    turnover_col: str = "turnover",
    str_window: int = 20,
    min_cross_section: int = 10,
) -> pd.DataFrame:
    """Compute all second-batch stock factors on an observed stock panel."""
    required = {
        code_col,
        date_col,
        close_col,
        high_col,
        low_col,
        return_col,
        volume_col,
        turnover_col,
    }
    missing = required - set(stock.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not {"dt", "index_return"}.issubset(index.columns):
        raise ValueError("index must contain dt and index_return")

    stock = stock.sort_values([code_col, date_col], kind="stable").copy()
    events = detect_market_events(
        stock,
        return_col=return_col,
        high_col=high_col,
        low_col=low_col,
        close_col=close_col,
        volume_col=volume_col,
        turnover_col=turnover_col,
    )
    stock = stock.drop(columns=list(events.columns), errors="ignore")
    stock = pd.concat([stock, events], axis=1)
    calendar = pd.to_datetime(index["dt"]).drop_duplicates().sort_values()
    calendar_index = pd.DatetimeIndex(calendar)
    market_returns = (
        index.assign(dt=pd.to_datetime(index["dt"]))
        .set_index("dt")["index_return"]
        .reindex(calendar_index)
    )

    valid_return = stock[return_col].where(
        stock["signal_tradable"]
    )
    mapped_market = pd.to_datetime(stock[date_col]).map(market_returns)
    sigma = compute_salience_sigma(valid_return, mapped_market)
    stock["_salience_weight"] = compute_salience_weights(
        sigma, stock[date_col], min_stocks=min_cross_section
    )
    stock["_valid_return"] = valid_return

    str_values: list[pd.Series] = []
    amp_frames: list[pd.DataFrame] = []
    keys: list[pd.DataFrame] = []
    for code, group in stock.groupby(code_col, sort=False):
        dates = pd.DatetimeIndex(pd.to_datetime(group[date_col]))
        weight = (
            group.set_index(dates)["_salience_weight"]
            .reindex(calendar_index)
            .astype(float)
        )
        returns = (
            group.set_index(dates)["_valid_return"]
            .reindex(calendar_index)
            .astype(float)
        )
        str_series = weight.rolling(str_window, min_periods=str_window).cov(returns)
        str_series.name = "str_salience_20"
        str_values.append(str_series.reindex(dates).to_numpy())

        close = group.set_index(dates)[close_col].reindex(calendar_index)
        high = group.set_index(dates)[high_col].reindex(calendar_index)
        low = group.set_index(dates)[low_col].reindex(calendar_index)
        valid = group.set_index(dates)["amplitude_base_valid"].reindex(calendar_index)
        amp = compute_amplitude_state_factors(close, high, low, valid)
        amp_frames.append(amp.reindex(dates))
        keys.append(group[[code_col, date_col]].copy())

    out = pd.concat(keys, ignore_index=True)
    out["str_salience_20"] = np.concatenate(str_values)
    amplitude_frame = pd.concat(amp_frames, ignore_index=True)
    for factor in AMPLITUDE_FACTORS:
        out[factor] = amplitude_frame[factor].to_numpy()
    return out


def causal_expanding_zscore(values: pd.Series, *, min_past: int = 60) -> pd.Series:
    """Standardize a value using only prior observations."""
    values = pd.to_numeric(values, errors="coerce").astype(float)
    past = values.shift(1)
    mean = past.expanding(min_periods=min_past).mean()
    std = past.expanding(min_periods=min_past).std()
    result = (values - mean) / std.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def compute_vol_turn_regime(
    index: pd.DataFrame,
    stock: pd.DataFrame,
    *,
    date_col: str = "dt",
    amount_col: str = "amount",
    market_cap_col: str = "market_cap",
    window: int = 250,
) -> pd.DataFrame:
    """Build trailing volatility-turnover market features.

    Market turnover is aggregated as sum(amount) / sum(total market cap), which
    avoids using index share volume whose base changes over long samples.
    """
    idx = index.assign(dt=pd.to_datetime(index[date_col])).sort_values("dt")
    idx = idx.drop_duplicates("dt").set_index("dt")
    close = pd.to_numeric(idx["close"], errors="coerce")
    index_return = pd.to_numeric(idx["index_return"], errors="coerce")

    daily_stock = (
        stock.assign(dt=pd.to_datetime(stock[date_col]))
        .groupby("dt", sort=True)
        .agg(amount=(amount_col, "sum"), market_cap=(market_cap_col, "sum"))
    )
    market_turnover = (
        daily_stock["amount"] / daily_stock["market_cap"].replace(0.0, np.nan)
    ).clip(lower=0.0, upper=1.0)
    aligned = pd.DataFrame(
        {
            "close": close,
            "index_return": index_return,
            "market_turnover": market_turnover,
        }
    ).sort_index()

    vol = (
        aligned["index_return"]
        .rolling(window, min_periods=window)
        .std()
        * np.sqrt(252.0)
    )
    turnover = aligned["market_turnover"].rolling(
        window, min_periods=window
    ).mean()
    kernel = (vol / turnover.replace(0.0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )
    vol_z = causal_expanding_zscore(vol)
    turnover_z = causal_expanding_zscore(turnover)
    heat = vol_z + turnover_z

    result = pd.DataFrame(
        {
            "market_vol_250": vol,
            "market_turnover_250": turnover,
            "vt_kernel_250": kernel,
            "vol_z_250": vol_z,
            "turnover_z_250": turnover_z,
            "vol_turn_heat_250": heat,
        },
        index=aligned.index,
    )
    conditions = [
        (vol_z > 0) & (turnover_z > 0),
        (vol_z > 0) & (turnover_z <= 0),
        (vol_z <= 0) & (turnover_z > 0),
        (vol_z <= 0) & (turnover_z <= 0),
    ]
    choices = ["high_vol_high_turn", "high_vol_low_turn", "low_vol_high_turn", "low_vol_low_turn"]
    result["regime_quadrant"] = np.select(conditions, choices, default="")
    result.loc[result[["vol_z_250", "turnover_z_250"]].isna().any(axis=1), "regime_quadrant"] = np.nan
    return result.reset_index()


def add_calendar_future_returns(
    stock: pd.DataFrame,
    calendar: pd.Series | list,
    *,
    horizons: tuple[int, ...] = (1, 3, 5),
    code_col: str = "代码",
    date_col: str = "dt",
    close_col: str = "close",
    path_col: str = "path_available",
) -> pd.DataFrame:
    """Add forward returns, invalidating gaps or suspensions within the path."""
    calendar_index = pd.DatetimeIndex(pd.to_datetime(pd.Series(calendar))).sort_values()
    additions = {f"future_return_{h}d": np.nan for h in horizons}
    addition_frame = pd.DataFrame(additions, index=stock.index)
    stock = pd.concat([stock, addition_frame], axis=1)

    for code, group in stock.groupby(code_col, sort=False):
        dates = pd.DatetimeIndex(pd.to_datetime(group[date_col]))
        close = group.set_index(dates)[close_col].reindex(calendar_index).astype(float)
        path_available = group.set_index(dates)[path_col].reindex(calendar_index).eq(True)
        for horizon in horizons:
            future_close = close.shift(-horizon)
            path_trading_days = (
                path_available.rolling(horizon, min_periods=horizon)
                .sum()
                .shift(-horizon)
            )
            returns = (future_close / close - 1.0).where(
                path_trading_days >= horizon
            )
            stock.loc[group.index, f"future_return_{horizon}d"] = returns.reindex(
                dates
            ).to_numpy()
    return stock
