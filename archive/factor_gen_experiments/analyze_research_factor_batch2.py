#!/usr/bin/env python3
"""Yearly stability diagnostics for the second research-factor batch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_FACTORS = (
    "str_salience_20",
    "amp_ideal_20_lam4",
    "amp_ideal_20_lam6",
)


def daily_rank_ic(
    values: pd.Series,
    returns: pd.Series,
    dates: pd.Series,
    *,
    min_obs: int,
) -> pd.Series:
    valid = values.notna() & returns.notna()
    counts = valid.groupby(dates).transform("sum")
    eligible = valid & counts.ge(min_obs)
    value_rank = values.groupby(dates).rank(pct=True)
    return_rank = returns.groupby(dates).rank(pct=True)
    return (
        return_rank.where(eligible)
        .groupby(dates)
        .corr(value_rank.where(eligible))
    )


def analyze(
    path: Path,
    factors: list[str],
    horizon: int,
    start_date: str | None,
    min_obs: int,
) -> pd.DataFrame:
    return_col = f"future_return_{horizon}d"
    columns = ["dt", "代码", "signal_tradable", return_col, *factors]
    data = pd.read_csv(
        path,
        usecols=columns,
        dtype={"代码": str},
    )
    if start_date:
        data = data[data["dt"] >= start_date]
    valid = data["signal_tradable"].astype(bool) & data[return_col].notna()
    for factor in factors:
        valid &= data[factor].notna()
    data = data.loc[valid].copy()
    data["year"] = data["dt"].str[:4]
    year_by_date = data[["dt", "year"]].drop_duplicates("dt").set_index("dt")["year"]

    rows = []
    for factor in factors:
        factor_data = data[data[factor].notna()].copy()
        factor_counts = factor_data[factor].groupby(factor_data["dt"]).transform(
            "size"
        )
        factor_data = factor_data[factor_counts.ge(min_obs)].copy()
        ic = daily_rank_ic(
            factor_data[factor],
            factor_data[return_col],
            factor_data["dt"],
            min_obs=min_obs,
        )
        yearly_ic = ic.groupby(ic.index.map(year_by_date)).agg(["mean", "std"])
        yearly_ic["icir"] = yearly_ic["mean"] / yearly_ic["std"].replace(0, np.nan)

        factor_rank = factor_data[factor].groupby(factor_data["dt"]).rank(pct=True)
        quantile = np.ceil(factor_rank * 10.0).clip(1, 10).astype(int)
        returns = (
            factor_data.assign(_quantile=quantile)
            .groupby(["year", "_quantile"])[return_col]
            .mean()
            .unstack("_quantile")
        )
        for year, row in yearly_ic.iterrows():
            rows.append(
                {
                    "factor": factor,
                    "year": year,
                    "ic_mean": row["mean"],
                    "icir": row["icir"],
                    "q1_return": returns.loc[year, 1],
                    "q10_return": returns.loc[year, 10],
                    "q1_minus_q10": returns.loc[year, 1] - returns.loc[year, 10],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factor_values", type=Path)
    parser.add_argument("--factors", nargs="+", default=DEFAULT_FACTORS)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--min-obs", type=int, default=30)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = analyze(
        args.factor_values,
        args.factors,
        args.horizon,
        args.start_date,
        args.min_obs,
    )
    if args.output:
        result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
