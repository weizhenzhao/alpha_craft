#!/usr/bin/env python3
"""Focused robustness checks for the APB_5d_mean20 research factor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_gen.custom_research_factors import compute_apb  # noqa: E402


PRICE_BASES = ("typical", "provided", "close")


def stock_path(universe: str) -> Path:
    return ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_stock_daily.csv"


def load_stock_data(universe: str) -> tuple[pd.DataFrame, dict]:
    usecols = [
        "代码", "简称", "时间", "最高价(元)", "最低价(元)", "收盘价(元)",
        "均价(元)", "成交量(万股)", "总市值(万元)",
    ]
    raw = pd.read_csv(stock_path(universe), usecols=usecols, low_memory=False)
    raw["代码"] = raw["代码"].astype(str).str.strip()
    raw["dt"] = pd.to_datetime(raw["时间"], errors="coerce").dt.normalize()
    raw = raw.dropna(subset=["dt", "代码"]).sort_values(
        ["代码", "dt"], kind="stable"
    ).reset_index(drop=True)

    numeric_cols = [
        "最高价(元)", "最低价(元)", "收盘价(元)", "均价(元)",
        "成交量(万股)", "总市值(万元)",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    data = pd.DataFrame(
        {
            "dt": raw["dt"],
            "代码": raw["代码"],
            "简称": raw["简称"],
            "high": raw["最高价(元)"],
            "low": raw["最低价(元)"],
            "close": raw["收盘价(元)"],
            "provided_vwap": raw["均价(元)"],
            "volume": raw["成交量(万股)"],
            "market_cap": raw["总市值(万元)"],
        }
    )
    data = data.dropna(subset=["high", "low", "close", "volume", "market_cap"])
    data = data[(data[["high", "low", "close", "volume", "market_cap"]] > 0).all(axis=1)].copy()
    data["typical_price"] = (data["high"] + data["low"] + data["close"]) / 3.0
    data["provided_price"] = data["provided_vwap"]
    data["close_price"] = data["close"]

    provided_in_range = data["provided_vwap"].between(data["low"], data["high"])
    audit = {
        "rows": int(len(data)),
        "stocks": int(data["代码"].nunique()),
        "date_min": str(data["dt"].min().date()),
        "date_max": str(data["dt"].max().date()),
        "provided_vwap_in_range_rate": round(float(provided_in_range.mean()), 4),
    }
    return data, audit


def add_apb_factors(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    for basis in PRICE_BASES:
        values = np.full(len(result), np.nan)
        price_col = f"{basis}_price" if basis != "close" else "close_price"
        for _, indices in result.groupby("代码", sort=False).indices.items():
            loc = result.index.get_indexer(indices)
            values[loc] = compute_apb(
                result.iloc[loc][price_col], result.iloc[loc]["volume"]
            ).to_numpy()
        result[f"apb_{basis}"] = values
    return result


def add_future_return(data: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    result = data.sort_values(["代码", "dt"], kind="stable").copy()
    future_close = result.groupby("代码")["close"].shift(-horizon)
    future_dt = result.groupby("代码")["dt"].shift(-horizon)
    gap_days = (future_dt - result["dt"]).dt.days
    result[f"future_return_{horizon}d"] = (
        future_close / result["close"] - 1.0
    ).where(gap_days <= horizon * 5)
    return result


def neutralize_apb(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from factor_gen.industry_neutralize import (  # noqa: PLC0415
        get_industry_for_df,
        neutralize_by_industry_and_mcap,
    )

    work = data[["dt", "代码", "market_cap"]].copy()
    work["行业类型"] = np.asarray(
        get_industry_for_df(work[["dt", "代码"]].copy(), str(ROOT), verbose=False)
    )
    result = data.copy()
    result["行业类型"] = work["行业类型"].to_numpy()
    stats = {}
    for basis in PRICE_BASES:
        factor = f"apb_{basis}"
        work["_value"] = result[factor].to_numpy()
        neutralized = neutralize_by_industry_and_mcap(
            work, "_value", "行业类型", "market_cap", "dt"
        )
        stats[factor] = {
            "raw_non_nan": int(result[factor].notna().sum()),
            "neutralized_non_nan": int(neutralized.notna().sum()),
        }
        result[factor] = neutralized.to_numpy()
    return result, stats


def make_evaluation_frame(data: pd.DataFrame, start_date: str, horizon: int = 5) -> pd.DataFrame:
    ret_col = f"future_return_{horizon}d"
    signal_return = data.groupby("代码")["close"].pct_change(fill_method=None)
    valid = (
        data["dt"].ge(pd.Timestamp(start_date))
        & data[ret_col].notna()
        & data["market_cap"].gt(0)
        & data["行业类型"].ne("未知")
        & ~data["简称"].fillna("").str.upper().str.contains("ST", na=False)
        & signal_return.abs().lt(0.095)
    )
    return data.loc[valid].copy()


def yearly_ic_metrics(
    evaluation: pd.DataFrame, universe: str, factor: str, horizon: int = 5
) -> list[dict]:
    ret_col = f"future_return_{horizon}d"
    rows = []
    for year, year_data in evaluation.groupby(evaluation["dt"].dt.year):
        valid = year_data.dropna(subset=[factor, ret_col])
        counts = valid.groupby("dt").size()
        valid = valid[valid["dt"].isin(counts[counts >= 30].index)]
        if valid.empty:
            continue
        daily_ic = []
        for _, group in valid.groupby("dt"):
            daily_ic.append(float(group[factor].rank().corr(group[ret_col].rank())))
        ic = pd.Series(daily_ic).dropna()
        ic_mean = float(ic.mean()) if len(ic) else np.nan
        ic_std = float(ic.std()) if len(ic) else np.nan
        rows.append(
            {
                "universe": universe,
                "price_basis": factor.removeprefix("apb_"),
                "year": int(year),
                "observations": int(len(valid)),
                "evaluation_days": int(valid["dt"].nunique()),
                "rank_ic_mean": ic_mean,
                "rank_ic_std": ic_std,
                "rank_icir": ic_mean / ic_std if ic_std and np.isfinite(ic_std) and ic_std > 0 else np.nan,
                "ic_positive_rate": float((ic > 0).mean()) if len(ic) else np.nan,
            }
        )
    return rows


def select_top_decile(group: pd.DataFrame, factor: str) -> pd.Series:
    ranks = group[factor].rank(method="first", ascending=False)
    top_count = max(1, int(np.ceil(len(group) * 0.10)))
    return ranks <= top_count


def attribution(
    frame: pd.DataFrame,
    selected: pd.Series,
    bucket_col: str,
) -> tuple[float, float]:
    portfolio = frame.loc[selected]
    benchmark = frame
    port_weights = portfolio[bucket_col].value_counts(normalize=True)
    bench_weights = benchmark[bucket_col].value_counts(normalize=True)
    port_returns = portfolio.groupby(bucket_col)["future_return_5d"].mean()
    bench_returns = benchmark.groupby(bucket_col)["future_return_5d"].mean()

    buckets = port_weights.index.union(bench_weights.index)
    allocation = 0.0
    selection = 0.0
    for bucket in buckets:
        pw = float(port_weights.get(bucket, 0.0))
        bw = float(bench_weights.get(bucket, 0.0))
        pr = float(port_returns.get(bucket, np.nan))
        br = float(bench_returns.get(bucket, np.nan))
        if pw != 0.0 or bw != 0.0:
            allocation += (pw - bw) * (br if np.isfinite(br) else 0.0)
        if pw != 0.0:
            selection += pw * (
                (pr if np.isfinite(pr) else 0.0)
                - (br if np.isfinite(br) else 0.0)
            )
    return allocation, selection


def top_group_daily(
    evaluation: pd.DataFrame, universe: str, factor: str
) -> list[dict]:
    rows = []
    for dt, group in evaluation.groupby("dt"):
        valid = group.dropna(subset=[factor, "future_return_5d"])
        counts_by_date = valid.groupby("dt").size()
        if int(counts_by_date.get(dt, 0)) < 30:
            continue
        selected = select_top_decile(valid, factor)
        portfolio = valid.loc[selected]
        benchmark_return = float(valid["future_return_5d"].mean())
        portfolio_return = float(portfolio["future_return_5d"].mean())
        industry_alloc, industry_selection = attribution(valid, selected, "行业类型")

        size_median = float(valid["market_cap"].median())
        size_frame = valid.copy()
        size_frame["size_bucket"] = np.where(
            size_frame["market_cap"] > size_median, "large", "small"
        )
        size_selected = selected.copy()
        size_alloc, size_selection = attribution(size_frame, size_selected, "size_bucket")

        industry_weights = portfolio["行业类型"].value_counts(normalize=True)
        top_returns = portfolio.sort_values("future_return_5d", ascending=False)["future_return_5d"]
        top10 = top_returns.head(min(10, len(top_returns)))
        return_sum = float(portfolio["future_return_5d"].sum())
        rows.append(
            {
                "universe": universe,
                "price_basis": factor.removeprefix("apb_"),
                "dt": dt,
                "stock_count": int(len(valid)),
                "top_stock_count": int(len(portfolio)),
                "portfolio_return_5d": portfolio_return,
                "benchmark_return_5d": benchmark_return,
                "excess_return_5d": portfolio_return - benchmark_return,
                "industry_allocation_return": industry_alloc,
                "industry_selection_return": industry_selection,
                "size_allocation_return": size_alloc,
                "size_selection_return": size_selection,
                "industry_count": int(len(industry_weights)),
                "max_industry_weight": float(industry_weights.max()),
                "industry_hhi": float((industry_weights ** 2).sum()),
                "small_stock_weight": float((portfolio["market_cap"] <= size_median).mean()),
                "top10_return_contribution": float(top10.sum() / len(portfolio)),
                "top10_return_share": float(top10.sum() / return_sum) if abs(return_sum) > 1e-12 else np.nan,
            }
        )
    return rows


def summarize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        "portfolio_return_5d", "benchmark_return_5d", "excess_return_5d",
        "industry_allocation_return", "industry_selection_return",
        "size_allocation_return", "size_selection_return", "stock_count",
        "top_stock_count", "industry_count", "max_industry_weight",
        "industry_hhi", "small_stock_weight", "top10_return_contribution",
        "top10_return_share",
    ]
    return daily.groupby(["universe", "price_basis"])[value_cols].mean().reset_index()


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    if frame.empty:
        return "N/A"
    cols = [str(col) for col in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        vals = []
        for value in row:
            if isinstance(value, float):
                vals.append(f"{value:.{digits}f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run(universe: str, start_date: str) -> None:
    data, audit = load_stock_data(universe)
    data = add_future_return(add_apb_factors(data))
    data, neutralization_stats = neutralize_apb(data)
    evaluation = make_evaluation_frame(data, start_date)

    yearly_rows = []
    daily_rows = []
    for basis in PRICE_BASES:
        factor = f"apb_{basis}"
        yearly_rows.extend(yearly_ic_metrics(evaluation, universe, factor))
        daily_rows.extend(top_group_daily(evaluation, universe, factor))
    yearly = pd.DataFrame(yearly_rows)
    daily = pd.DataFrame(daily_rows)
    summary = summarize_daily(daily)

    output_dir = ROOT / "data" / "research_factor_lab" / universe / "apb_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    yearly_path = output_dir / "yearly_metrics.csv"
    daily_path = output_dir / "top_group_daily.csv"
    summary_path = output_dir / "top_group_summary.csv"
    meta_path = output_dir / "run_meta.json"
    report_path = output_dir / "report.md"
    yearly.to_csv(yearly_path, index=False, encoding="utf-8-sig")
    daily.to_csv(daily_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    meta = {
        "universe": universe,
        "start_date": start_date,
        "horizon_days": 5,
        "data_audit": audit,
        "neutralization_stats": neutralization_stats,
        "evaluation_rows": int(len(evaluation)),
        "evaluation_dates": int(evaluation["dt"].nunique()),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    typical_yearly = yearly[yearly["price_basis"] == "typical"]
    basis_summary = yearly.groupby("price_basis").agg(
        observations=("observations", "sum"),
        evaluation_days=("evaluation_days", "sum"),
        rank_ic_mean=("rank_ic_mean", "mean"),
        rank_icir=("rank_icir", "mean"),
        ic_positive_rate=("ic_positive_rate", "mean"),
    ).reset_index()
    report = [
        f"# APB validation: {universe}",
        "",
        f"- evaluation: `{start_date} ~ {audit['date_max']}`",
        f"- rows/stocks: `{audit['rows']} / {audit['stocks']}`",
        f"- provided VWAP in [low, high] rate: `{audit['provided_vwap_in_range_rate']:.2%}`",
        "",
        "## Yearly typical-price metrics",
        "",
        markdown_table(typical_yearly),
        "",
        "## Price-basis average yearly metrics",
        "",
        markdown_table(basis_summary),
        "",
        "## Top-group source summary",
        "",
        markdown_table(summary),
        "",
        "Output files:",
        f"- `{yearly_path.relative_to(ROOT)}`",
        f"- `{daily_path.relative_to(ROOT)}`",
        f"- `{summary_path.relative_to(ROOT)}`",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"[done] {output_dir}")
    print(summary.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", required=True, choices=["csi300", "csi500", "csi1000"])
    parser.add_argument("--start-date", default="2015-01-01")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.universe, args.start_date)
