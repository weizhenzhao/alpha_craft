#!/usr/bin/env python3
"""Research-factor laboratory for the first QuantsPlaybook batch.

This runner is deliberately isolated from production caches and model weights.
It computes factors using full history, neutralizes them, evaluates 1/3/5-day
RankIC and quantile returns, and writes a small report under
data/research_factor_lab/<universe>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_gen.custom_research_factors import (  # noqa: E402
    RESEARCH_FACTORS,
    compute_custom_research_factors,
    normalize_turnover,
    purify_against_lag,
)


HOLDING_PERIODS = (1, 3, 5)


@dataclass
class LabConfig:
    universe: str
    start_date: str | None
    end_date: str | None
    output_dir: Path
    vwap_source: str
    neutralize: bool
    exclude_st: bool
    exclude_limit: bool
    limit_threshold: float
    min_stocks: int
    quantiles: int
    sample_stocks: int | None


def _stock_path(universe: str) -> Path:
    return ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_stock_daily.csv"


def _index_path(universe: str) -> Path:
    return ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_index_daily.csv"


def load_stock_data(path: Path, vwap_source: str) -> tuple[pd.DataFrame, dict]:
    usecols = [
        "代码", "简称", "时间", "开盘价(元)", "最高价(元)", "最低价(元)",
        "收盘价(元)", "均价(元)", "成交量(万股)", "成交金额(万元)",
        "换手率(%)", "总市值(万元)",
    ]
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, usecols=usecols)
    raw["代码"] = raw["代码"].astype(str).str.strip()
    raw["dt"] = pd.to_datetime(raw["时间"], errors="coerce").dt.normalize()
    raw = raw.dropna(subset=["dt", "代码"])
    raw = raw.sort_values(["代码", "dt"], kind="stable").reset_index(drop=True)

    for col in ["开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)", "均价(元)", "成交量(万股)", "成交金额(万元)", "总市值(万元)"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    df = pd.DataFrame(
        {
            "代码": raw["代码"],
            "简称": raw.get("简称", ""),
            "dt": raw["dt"],
            "open": raw["开盘价(元)"],
            "high": raw["最高价(元)"],
            "low": raw["最低价(元)"],
            "close": raw["收盘价(元)"],
            "provided_vwap": raw["均价(元)"],
            "volume": raw["成交量(万股)"],
            "amount": raw["成交金额(万元)"],
            "turnover": normalize_turnover(raw["换手率(%)"]),
            "market_cap": raw["总市值(万元)"],
        }
    )
    df = df.dropna(subset=["high", "low", "close", "volume"])
    df = df[(df[["high", "low", "close", "volume"]] > 0).all(axis=1)].copy()

    valid_vwap = df["provided_vwap"].between(df["low"], df["high"])
    if vwap_source == "provided":
        df["typical_price"] = df["provided_vwap"]
    elif vwap_source == "close":
        df["typical_price"] = df["close"]
    else:
        df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3.0

    vwap_pass_rate = float(valid_vwap.mean()) if len(valid_vwap) else 0.0
    audit = {
        "rows": int(len(df)),
        "stocks": int(df["代码"].nunique()),
        "date_min": str(df["dt"].min().date()),
        "date_max": str(df["dt"].max().date()),
        "provided_vwap_in_range_rate": round(vwap_pass_rate, 4),
        "turnover_missing_rate": round(float(df["turnover"].isna().mean()), 4),
    }
    return df, audit


def load_index_data(path: Path) -> pd.DataFrame:
    idx = pd.read_csv(path, encoding="utf-8-sig")
    idx["dt"] = pd.to_datetime(idx["trade_date"], errors="coerce").dt.normalize()
    idx = idx.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt")
    close = pd.to_numeric(idx["close"], errors="coerce")
    idx["index_return"] = close.pct_change(fill_method=None)
    return idx[["dt", "index_return"]].copy()


def add_future_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["代码", "dt"], kind="stable").copy()
    for horizon in HOLDING_PERIODS:
        future_close = df.groupby("代码")["close"].shift(-horizon)
        future_dt = df.groupby("代码")["dt"].shift(-horizon)
        gap_days = (future_dt - df["dt"]).dt.days
        ret = future_close / df["close"] - 1.0
        df[f"future_return_{horizon}d"] = ret.where(gap_days <= horizon * 5)
    return df


def neutralize_factors(df: pd.DataFrame, factors: list[str]) -> tuple[pd.DataFrame, dict]:
    from factor_gen.industry_neutralize import (  # noqa: PLC0415
        get_industry_for_df,
        neutralize_by_industry_and_mcap,
    )

    work = df[["dt", "代码", "market_cap"]].copy()
    industry = get_industry_for_df(work[["dt", "代码"]].copy(), str(ROOT), verbose=False)
    work["行业类型"] = np.asarray(industry)
    stats = {}
    neutralized = df.copy()
    for factor in factors:
        raw = pd.to_numeric(neutralized[factor], errors="coerce")
        work["_value"] = raw.to_numpy()
        values = neutralize_by_industry_and_mcap(
            work, "_value", "行业类型", "market_cap", "dt"
        )
        neutralized[factor] = values.to_numpy()
        stats[factor] = {
            "raw_non_nan": int(raw.notna().sum()),
            "neutralized_non_nan": int(values.notna().sum()),
        }
    return neutralized, stats


def rank_corr(left: pd.Series, right: pd.Series) -> float:
    return float(left.rank().corr(right.rank()))


def markdown_table(df: pd.DataFrame, float_format: str = ".4f") -> str:
    if df.empty:
        return "N/A"
    columns = [str(column) for column in df.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in df.itertuples(index=False, name=None):
        values = [format(value, float_format) if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def evaluate_metric(
    df: pd.DataFrame,
    factor: str,
    horizon: int,
    *,
    min_stocks: int,
    quantiles: int,
) -> dict:
    ret_col = f"future_return_{horizon}d"
    valid = df.dropna(subset=[factor, ret_col])
    daily_counts = valid.groupby("dt").size()
    included_dates = set(daily_counts[daily_counts >= min_stocks].index)
    valid = valid[valid["dt"].isin(included_dates)]
    if valid.empty:
        return {"factor": factor, "horizon": horizon, "observations": 0}

    daily_ic_values = []
    for dt, group in valid.groupby("dt"):
        daily_ic_values.append((dt, rank_corr(group[factor], group[ret_col])))
    daily_ic = pd.Series(dict(daily_ic_values)).dropna()
    daily_quantiles = []
    for dt, group in valid.groupby("dt"):
        if group[factor].nunique() < quantiles:
            continue
        labels = pd.qcut(group[factor].rank(method="first"), quantiles, labels=False)
        daily_quantiles.append(
            pd.DataFrame({"dt": dt, "quantile": labels, "ret": group[ret_col].to_numpy()})
        )
    quantile_frame = pd.concat(daily_quantiles, ignore_index=True) if daily_quantiles else pd.DataFrame()
    if quantile_frame.empty:
        quantile_returns = pd.Series(dtype=float)
    else:
        daily_mean = quantile_frame.groupby(["dt", "quantile"])["ret"].mean().reset_index()
        quantile_returns = daily_mean.groupby("quantile")["ret"].mean()

    ic_mean = float(daily_ic.mean()) if len(daily_ic) else np.nan
    ic_std = float(daily_ic.std()) if len(daily_ic) else np.nan
    q_low = float(quantile_returns.get(0, np.nan))
    q_high = float(quantile_returns.get(quantiles - 1, np.nan))
    monotonicity = (
        rank_corr(quantile_returns, pd.Series(range(len(quantile_returns)), dtype=float))
        if len(quantile_returns) > 2
        else np.nan
    )
    return {
        "factor": factor,
        "horizon": horizon,
        "observations": int(len(valid)),
        "evaluation_days": int(valid["dt"].nunique()),
        "rank_ic_mean": ic_mean,
        "rank_ic_std": ic_std,
        "rank_icir": ic_mean / ic_std if ic_std and np.isfinite(ic_std) and ic_std > 0 else np.nan,
        "ic_positive_rate": float((daily_ic > 0).mean()) if len(daily_ic) else np.nan,
        "quantile_1_return": q_low,
        f"quantile_{quantiles}_return": q_high,
        "quantile_long_short": q_high - q_low,
        "quantile_monotonicity": monotonicity,
    }


def load_existing_cache(universe: str, start_date, end_date) -> pd.DataFrame | None:
    path = ROOT / f"factor_cache_{universe}" / "factor_values.parquet"
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(path).names
        alpha_cols = [c for c in schema_names if c.startswith("alpha_") and c[6:].isdigit()]
        columns = ["dt", "代码"] + alpha_cols
        cache = pd.read_parquet(path, columns=columns)
    except Exception as exc:
        print(f"[cache] Skip existing-factor correlation: {type(exc).__name__}: {exc}")
        return None
    cache["dt"] = pd.to_datetime(cache["dt"], errors="coerce").dt.normalize()
    cache = cache.dropna(subset=["dt"])
    if start_date:
        cache = cache[cache["dt"] >= pd.Timestamp(start_date)]
    if end_date:
        cache = cache[cache["dt"] <= pd.Timestamp(end_date)]
    return cache


def existing_factor_correlations(
    factors: pd.DataFrame,
    cache: pd.DataFrame | None,
    *,
    min_stocks_per_day: int = 10,
    min_days: int = 20,
) -> pd.DataFrame:
    """Compare new factors against cached alpha columns day by day.

    口径：逐日横截面 Spearman——在每个交易日的截面内对成对完整样本排名后取
    日内 Pearson（等价于当日截面 Spearman），再对交易日聚合 mean/std/p95/max。
    这与生产 rolling_train.mean_daily_spearman 的"按日算再平均"一致，避免
    pooled 口径把因子的跨日水平漂移混进冗余判断。旧 pooled 值仅作审计对照
    保留在 pooled_spearman_corr 列。
    """
    columns = [
        "factor",
        "existing_factor",
        "daily_spearman_mean",
        "daily_spearman_std",
        "daily_spearman_abs_p95",
        "daily_spearman_abs_max",
        "days",
        "observations",
        "pooled_spearman_corr",
    ]
    if cache is None or cache.empty:
        return pd.DataFrame(columns=columns)
    merged = factors.merge(cache, on=["dt", "代码"], how="inner")
    alpha_cols = [c for c in cache.columns if c.startswith("alpha_")]
    custom_cols = [c for c in factors.columns if c not in {"dt", "代码"}]
    if not custom_cols or not alpha_cols or merged.empty:
        return pd.DataFrame(columns=columns)

    daily_cells: dict[tuple[str, str], list[float]] = {}
    for _, group in merged.groupby("dt"):
        if len(group) < min_stocks_per_day:
            continue
        ranked = group[custom_cols + alpha_cols].rank()
        corr_matrix = ranked.corr()
        for factor in custom_cols:
            if group[factor].notna().sum() < min_stocks_per_day:
                continue
            for existing in alpha_cols:
                value = corr_matrix.loc[factor, existing]
                if pd.notna(value):
                    daily_cells.setdefault((factor, existing), []).append(float(value))

    rows = []
    for (factor, existing), values in daily_cells.items():
        if len(values) < min_days:
            continue
        pair = merged[[factor, existing]].dropna()
        if len(pair) < 100:
            continue
        series = pd.Series(values, dtype=float)
        rows.append(
            {
                "factor": factor,
                "existing_factor": existing,
                "daily_spearman_mean": float(series.mean()),
                "daily_spearman_std": float(series.std(ddof=1)) if len(series) > 1 else np.nan,
                "daily_spearman_abs_p95": float(series.abs().quantile(0.95)),
                "daily_spearman_abs_max": float(series.abs().max()),
                "days": int(len(series)),
                "observations": int(len(pair)),
                "pooled_spearman_corr": rank_corr(pair[factor], pair[existing]),
            }
        )
    result = pd.DataFrame(rows, columns=columns)
    if result.empty:
        return result
    return result.reindex(
        result["daily_spearman_mean"].abs().sort_values(ascending=False).index
    )


def write_report(
    path: Path,
    config: LabConfig,
    audit: dict,
    metrics: pd.DataFrame,
    factor_corr: pd.DataFrame,
    existing_corr: pd.DataFrame,
    output_files: dict,
) -> None:
    eval_metrics = metrics[metrics["observations"] > 0].copy()
    best = eval_metrics.sort_values("rank_icir", ascending=False).head(10)
    best_table = markdown_table(best)
    factor_corr_table = markdown_table(
        factor_corr.rename_axis("factor").reset_index(), float_format=".3f"
    )
    existing_corr_table = markdown_table(existing_corr.head(25), float_format=".3f")
    lines = [
        "# 第一批研报因子实验报告",
        "",
        f"- universe: `{config.universe}`",
        f"- evaluation: `{audit['date_min']} ~ {audit['date_max']}` (full data), lab window: `{config.start_date} ~ {config.end_date}`",
        f"- rows/stocks: `{audit['rows']} / {audit['stocks']}`",
        f"- APB price basis: `{config.vwap_source}`",
        f"- provided VWAP in [low, high] rate: `{audit['provided_vwap_in_range_rate']:.2%}`",
        f"- turnover missing rate: `{audit['turnover_missing_rate']:.2%}`",
        "",
        "## Top metrics",
        "",
        best_table,
        "",
        "## Custom-factor correlations",
        "",
        factor_corr_table,
        "",
        "## Strongest existing-factor correlations",
        "",
        existing_corr_table if not existing_corr.empty else "Cache not available.",
        "",
        "## Output files",
        "",
    ]
    for key, value in output_files.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend([
        "",
        "This lab does not modify production factor caches, model weights, or prediction outputs.",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config: LabConfig) -> None:
    stock, audit = load_stock_data(_stock_path(config.universe), config.vwap_source)
    if config.sample_stocks:
        sample_mask = pd.Series(True, index=stock.index)
        if config.start_date:
            sample_mask &= stock["dt"] >= pd.Timestamp(config.start_date)
        if config.end_date:
            sample_mask &= stock["dt"] <= pd.Timestamp(config.end_date)
        eligible_codes = sorted(stock.loc[sample_mask, "代码"].unique())
        sampled_codes = eligible_codes[: config.sample_stocks]
        stock = stock[stock["代码"].isin(sampled_codes)].copy()
        audit["sampled_rows"] = int(len(stock))
        audit["sampled_stocks"] = int(stock["代码"].nunique())
        audit["sampled_evaluation_stocks"] = len(sampled_codes)
    index = load_index_data(_index_path(config.universe))
    print(f"[data] {audit}")

    factor_frame = compute_custom_research_factors(
        stock,
        index,
        apb_price_col="typical_price",
    )
    data = stock.merge(factor_frame, on=["dt", "代码"], how="left", validate="one_to_one")
    data = data.sort_values(["代码", "dt"], kind="stable").reset_index(drop=True)
    data["pure_ivol_20"] = purify_against_lag(data, "pure_ivol_20")
    data = add_future_returns(data)

    if config.neutralize:
        data, neutralization_stats = neutralize_factors(data, list(RESEARCH_FACTORS))
        print(f"[neutralize] {neutralization_stats}")

    signal_return = data.groupby("代码")["close"].pct_change(fill_method=None)
    valid = pd.Series(True, index=data.index)
    if config.exclude_st:
        valid &= ~data["简称"].fillna("").str.upper().str.contains("ST", na=False)
    if config.exclude_limit:
        valid &= signal_return.abs() < config.limit_threshold
    for horizon in HOLDING_PERIODS:
        valid &= data[f"future_return_{horizon}d"].notna()

    eval_start_mask = pd.Series(True, index=data.index)
    if config.start_date:
        eval_start_mask &= data["dt"] >= pd.Timestamp(config.start_date)
    if config.end_date:
        eval_start_mask &= data["dt"] <= pd.Timestamp(config.end_date)
    eval_data = data[eval_start_mask & valid].copy()

    metric_rows = [
        evaluate_metric(
            eval_data,
            factor,
            horizon,
            min_stocks=config.min_stocks,
            quantiles=config.quantiles,
        )
        for factor in RESEARCH_FACTORS
        for horizon in HOLDING_PERIODS
    ]
    metrics = pd.DataFrame(metric_rows)
    factor_corr = eval_data[list(RESEARCH_FACTORS)].rank().corr().round(3)
    existing_corr = existing_factor_correlations(
        eval_data[["dt", "代码"] + list(RESEARCH_FACTORS)],
        load_existing_cache(config.universe, config.start_date, config.end_date),
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = config.output_dir / "factor_metrics.csv"
    quantile_path = config.output_dir / "factor_quantile_returns.csv"
    custom_corr_path = config.output_dir / "factor_correlation.csv"
    existing_corr_path = config.output_dir / "existing_factor_correlation.csv"
    values_path = config.output_dir / "factor_values.parquet"
    audit_path = config.output_dir / "run_meta.json"
    report_path = config.output_dir / "report.md"

    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    factor_corr.to_csv(custom_corr_path, encoding="utf-8-sig")
    existing_corr.to_csv(existing_corr_path, index=False, encoding="utf-8-sig")

    quantile_rows = []
    for factor in RESEARCH_FACTORS:
        valid_factor = eval_data.dropna(subset=[factor])
        for dt, group in valid_factor.groupby("dt"):
            if group[factor].nunique() < config.quantiles:
                continue
            labels = pd.qcut(group[factor].rank(method="first"), config.quantiles, labels=False)
            for quantile, ret in zip(labels, group[f"future_return_1d"]):
                quantile_rows.append({"factor": factor, "dt": dt, "quantile": int(quantile), "return_1d": float(ret)})
    pd.DataFrame(quantile_rows).to_csv(quantile_path, index=False, encoding="utf-8-sig")

    output_columns = ["dt", "代码", "简称"] + list(RESEARCH_FACTORS) + [
        "future_return_1d", "future_return_3d", "future_return_5d"
    ]
    try:
        data[output_columns].to_parquet(values_path, index=False)
    except Exception as exc:
        values_path = values_path.with_suffix(".csv")
        data[output_columns].to_csv(values_path, index=False, encoding="utf-8-sig")
        print(f"[output] Parquet unavailable ({exc}); wrote CSV instead.")

    output_files = {
        "metrics": metrics_path,
        "quantile_returns": quantile_path,
        "factor_correlation": custom_corr_path,
        "existing_factor_correlation": existing_corr_path,
        "factor_values": values_path,
        "report": report_path,
    }
    meta = {
        "config": config.__dict__,
        "data_audit": audit,
        "neutralized": config.neutralize,
        "evaluation_rows": int(len(eval_data)),
        "evaluation_dates": int(eval_data["dt"].nunique()),
    }
    audit_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_report(
        report_path,
        config,
        audit,
        metrics,
        factor_corr,
        existing_corr,
        {
            key: str(value.relative_to(ROOT)) if value.is_relative_to(ROOT) else str(value)
            for key, value in output_files.items()
        },
    )
    print(f"[done] {config.output_dir}")
    print(metrics.sort_values("rank_icir", ascending=False).head(10).to_string(index=False))


def parse_args() -> LabConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi800", "csi1000"])
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--output-root", default=str(ROOT / "data" / "research_factor_lab"))
    parser.add_argument("--vwap-source", choices=["typical", "provided", "close"], default="typical")
    parser.add_argument("--no-neutralize", action="store_true")
    parser.add_argument("--include-st", action="store_true")
    parser.add_argument("--include-limit", action="store_true")
    parser.add_argument("--limit-threshold", type=float, default=0.095)
    parser.add_argument("--min-stocks", type=int, default=30)
    parser.add_argument("--quantiles", type=int, default=10)
    parser.add_argument(
        "--sample-stocks",
        type=int,
        default=None,
        help="Deterministically keep the first N stock codes for a smoke run.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_root) / args.universe
    return LabConfig(
        universe=args.universe,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=output_dir,
        vwap_source=args.vwap_source,
        neutralize=not args.no_neutralize,
        exclude_st=not args.include_st,
        exclude_limit=not args.include_limit,
        limit_threshold=args.limit_threshold,
        min_stocks=args.min_stocks,
        quantiles=args.quantiles,
        sample_stocks=args.sample_stocks,
    )


if __name__ == "__main__":
    run(parse_args())
