#!/usr/bin/env python3
"""Pure calculations for the first batch of research-report factors.

All functions use only information available at or before the signal date.
They intentionally return NaN, rather than a fallback value, when a window has
insufficient observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


RESEARCH_FACTORS = (
    "apb_5d_mean20",
    "low_amp_mom_160",
    "resid_mom_120",
    "pure_ivol_20",
    "cgo_250",
)


def normalize_turnover(values: pd.Series) -> pd.Series:
    """Convert turnover to a fraction in [0, 1], accepting 1.3% or 0.013."""
    turnover = pd.to_numeric(values, errors="coerce")
    turnover = turnover.replace([np.inf, -np.inf], np.nan)
    median = float(turnover.median()) if turnover.notna().any() else 0.0
    if median > 0.5:
        turnover = turnover / 100.0
    return turnover.clip(lower=0.0, upper=1.0)


def compute_apb(
    price: pd.Series,
    volume: pd.Series,
    *,
    window: int = 5,
    smooth_window: int = 20,
) -> pd.Series:
    """Compute log(equal-weight price / volume-weighted price).

    Volume concentrated at lower prices produces a positive value; volume at
    higher prices produces a negative value.
    """
    price = pd.to_numeric(price, errors="coerce")
    volume = pd.to_numeric(volume, errors="coerce")
    dollar = (price * volume).replace([np.inf, -np.inf], np.nan)
    equal_mean = price.rolling(window, min_periods=window).mean()
    volume_mean = dollar.rolling(window, min_periods=window).sum() / volume.rolling(
        window, min_periods=window
    ).sum()
    apb = np.log(equal_mean / volume_mean.replace(0.0, np.nan))
    if smooth_window > 1:
        apb = apb.rolling(smooth_window, min_periods=smooth_window).mean()
    return apb.replace([np.inf, -np.inf], np.nan)


def compute_low_amplitude_momentum(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    window: int = 160,
    low_amplitude_ratio: float = 0.70,
) -> pd.Series:
    """Sum returns on the least-amplitude days in the trailing window."""
    close = pd.to_numeric(close, errors="coerce").astype(float)
    high = pd.to_numeric(high, errors="coerce").astype(float)
    low = pd.to_numeric(low, errors="coerce").astype(float)
    returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    amplitude = ((high - low) / close.abs()).replace([np.inf, -np.inf], np.nan)

    n = len(close)
    result = np.full(n, np.nan)
    if n < window:
        return pd.Series(result, index=close.index, name="low_amp_mom_160")

    ret_windows = np.lib.stride_tricks.sliding_window_view(returns.to_numpy(), window)
    amp_windows = np.lib.stride_tricks.sliding_window_view(amplitude.to_numpy(), window)
    order = np.argsort(amp_windows, axis=1, kind="stable")
    keep = max(1, int(np.floor(window * low_amplitude_ratio)))
    selected_returns = np.take_along_axis(ret_windows, order[:, :keep], axis=1)
    result[window - 1 :] = selected_returns.sum(axis=1)
    return pd.Series(result, index=close.index, name="low_amp_mom_160")


def compute_residual_factors(
    stock_return: pd.Series,
    index_return: pd.Series,
    *,
    momentum_window: int = 120,
    ivol_window: int = 20,
) -> tuple[pd.Series, pd.Series]:
    """Return rolling residual momentum and negative residual volatility."""
    stock = pd.to_numeric(stock_return, errors="coerce").astype(float)
    market = pd.to_numeric(index_return, errors="coerce").astype(float)
    aligned = pd.concat([stock, market], axis=1, keys=["stock", "market"]).dropna()

    beta = pd.Series(np.nan, index=stock.index, dtype=float)
    residual = pd.Series(np.nan, index=stock.index, dtype=float)
    if len(aligned) >= 2:
        cov = aligned["stock"].rolling(momentum_window, min_periods=momentum_window).cov(
            aligned["market"]
        )
        var = aligned["market"].rolling(momentum_window, min_periods=momentum_window).var()
        beta_fit = (cov / var.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
        stock_mean = aligned["stock"].rolling(
            momentum_window, min_periods=momentum_window
        ).mean()
        market_mean = aligned["market"].rolling(
            momentum_window, min_periods=momentum_window
        ).mean()
        alpha_fit = stock_mean - beta_fit * market_mean
        fitted = alpha_fit + beta_fit * aligned["market"]
        fitted_values = (aligned["stock"] - fitted).replace([np.inf, -np.inf], np.nan)
        beta.loc[aligned.index] = beta_fit
        residual.loc[aligned.index] = fitted_values

    momentum = residual.rolling(momentum_window, min_periods=momentum_window).sum()
    ivol = -residual.rolling(ivol_window, min_periods=ivol_window).std()
    momentum.name = "resid_mom_120"
    ivol.name = "pure_ivol_20"
    return momentum, ivol


def compute_cgo(
    close: pd.Series,
    turnover_fraction: pd.Series,
    *,
    window: int = 250,
) -> pd.Series:
    """Compute capital-gain outstanding using turnover-decayed cost.

    The rolling reference price weights each historical close by that day's
    turnover and by the product of subsequent turnover-complemented weights.
    Missing turnover contributes zero new volume and keeps the prior cost.
    """
    close = pd.to_numeric(close, errors="coerce").astype(float)
    turnover = normalize_turnover(turnover_fraction)
    result = np.full(len(close), np.nan)

    nodes: list[list[float]] = []
    weighted_sum = 0.0
    weight_sum = 0.0

    for i, (close_i, turn_i) in enumerate(zip(close.to_numpy(), turnover.to_numpy())):
        if not np.isfinite(close_i) or close_i <= 0:
            # A non-tradable row cannot add a new cost basis.
            decay = 1.0
            new_weight = 0.0
        else:
            decay = 1.0 if not np.isfinite(turn_i) else 1.0 - turn_i
            new_weight = 0.0 if not np.isfinite(turn_i) else turn_i

        weighted_sum *= decay
        weight_sum *= decay
        for node in nodes:
            node[0] *= decay

        if new_weight > 0:
            nodes.append([new_weight, float(close_i)])
            weighted_sum += new_weight * float(close_i)
            weight_sum += new_weight

        while len(nodes) > window:
            old_weight, old_price = nodes.pop(0)
            weighted_sum -= old_weight * old_price
            weight_sum -= old_weight

        if weight_sum > 1e-12 and np.isfinite(close_i) and close_i > 0:
            reference_price = weighted_sum / weight_sum
            result[i] = (close_i - reference_price) / close_i

    return pd.Series(result, index=close.index, name="cgo_250")


def purify_against_lag(
    df: pd.DataFrame,
    factor: str,
    *,
    code_col: str = "代码",
    date_col: str = "dt",
) -> pd.Series:
    """Remove cross-sectional persistence explained by the previous factor value."""
    values = pd.to_numeric(df[factor], errors="coerce")
    lagged = values.groupby(df[code_col]).shift(1)
    out = pd.Series(np.nan, index=df.index, dtype=float)

    pooled = pd.DataFrame({"y": values, "x": lagged, "_dt": df[date_col]}).dropna(
        subset=["y", "x"]
    )
    for _, group in pooled.groupby("_dt"):
        if len(group) < 3 or group["x"].nunique() < 2:
            continue
        x = group["x"].to_numpy(dtype=float)
        y = group["y"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        out.loc[group.index] = y - (intercept + slope * x)
    return out


def compute_custom_research_factors(
    stock: pd.DataFrame,
    index: pd.DataFrame,
    *,
    code_col: str = "代码",
    date_col: str = "dt",
    close_col: str = "close",
    high_col: str = "high",
    low_col: str = "low",
    volume_col: str = "volume",
    apb_price_col: str = "typical_price",
    turnover_col: str = "turnover",
) -> pd.DataFrame:
    """Compute all first-batch factors for a sorted stock panel."""
    required = {code_col, date_col, close_col, high_col, low_col, volume_col, apb_price_col, turnover_col}
    missing = required - set(stock.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not {"dt", "index_return"}.issubset(index.columns):
        raise ValueError("index must contain dt and index_return")

    out = stock[[code_col, date_col]].copy()
    stock = stock.sort_values([code_col, date_col], kind="stable")
    out = out.sort_values([code_col, date_col], kind="stable")

    index_returns = index.assign(dt=pd.to_datetime(index["dt"])).set_index("dt")["index_return"]
    pieces: dict[str, pd.Series] = {}

    for _, group in stock.groupby(code_col, sort=False):
        dates = pd.to_datetime(group[date_col])
        market_ret = pd.to_numeric(dates.map(index_returns), errors="coerce")
        stock_ret = pd.to_numeric(group[close_col], errors="coerce").pct_change(fill_method=None)
        apb = compute_apb(group[apb_price_col], group[volume_col])
        low_amp = compute_low_amplitude_momentum(
            group[close_col], group[high_col], group[low_col]
        )
        residual_mom, ivol = compute_residual_factors(stock_ret, market_ret)
        cgo = compute_cgo(group[close_col], group[turnover_col])
        for name, values in (
            ("apb_5d_mean20", apb),
            ("low_amp_mom_160", low_amp),
            ("resid_mom_120", residual_mom),
            ("pure_ivol_20", ivol),
            ("cgo_250", cgo),
        ):
            pieces.setdefault(name, []).append(values)

    for name in RESEARCH_FACTORS:
        out[name] = pd.concat(pieces[name]).sort_index()
    return out
