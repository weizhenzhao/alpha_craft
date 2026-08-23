#!/usr/bin/env python3
"""Laboratory runner for the second QuantsPlaybook research-factor batch.

This runner is isolated from production caches and model weights. It evaluates
STR, amplitude state decomposition, and market volatility-turnover features
with explicit limit, suspension, adjustment, and calendar handling.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_gen.custom_research_factors_batch2 import (  # noqa: E402
    AMPLITUDE_FACTORS,
    RESEARCH_FACTORS_BATCH2,
    REGIME_FEATURES,
    add_calendar_future_returns,
    compute_custom_research_factors_batch2,
    compute_vol_turn_regime,
    detect_market_events,
    normalize_percentage,
)
from factor_gen.run_research_factor_lab import (  # noqa: E402
    evaluate_metric,
    existing_factor_correlations,
    load_existing_cache,
    markdown_table,
    neutralize_factors,
    rank_corr,
)


HOLDING_PERIODS = (1, 3, 5)
REGIME_HORIZONS = (1, 5, 10, 20)


@dataclass
class Batch2Config:
    universe: str
    start_date: str | None
    end_date: str | None
    output_dir: Path
    neutralize: bool
    exclude_st: bool
    exclude_limit: bool
    min_stocks: int
    quantiles: int
    sample_stocks: int | None


def _stock_path(universe: str) -> Path:
    return ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_stock_daily.csv"


def _index_path(universe: str) -> Path:
    return ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_index_daily.csv"


def load_index_data_batch2(path: Path) -> pd.DataFrame:
    """Load index levels while retaining close for regime diagnostics."""
    idx = pd.read_csv(path, encoding="utf-8-sig")
    idx["dt"] = pd.to_datetime(idx["trade_date"], errors="coerce").dt.normalize()
    idx = idx.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt")
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    idx["index_return"] = idx["close"].pct_change(fill_method=None)
    return idx[["dt", "close", "index_return"]].copy()


def load_stock_data(path: Path) -> tuple[pd.DataFrame, dict]:
    usecols = [
        "代码",
        "简称",
        "时间",
        "最高价(元)",
        "最低价(元)",
        "收盘价(元)",
        "前收盘价(元)",
        "涨跌幅(%)",
        "成交量(万股)",
        "成交金额(万元)",
        "换手率(%)",
        "总市值(万元)",
    ]
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, usecols=usecols)
    raw["代码"] = raw["代码"].astype(str).str.strip()
    raw["dt"] = pd.to_datetime(raw["时间"], errors="coerce").dt.normalize()
    raw = raw.dropna(subset=["dt", "代码"]).sort_values(
        ["代码", "dt"], kind="stable"
    ).reset_index(drop=True)

    numeric_cols = [
        "最高价(元)",
        "最低价(元)",
        "收盘价(元)",
        "前收盘价(元)",
        "涨跌幅(%)",
        "成交量(万股)",
        "成交金额(万元)",
        "换手率(%)",
        "总市值(万元)",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    df = pd.DataFrame(
        {
            "代码": raw["代码"],
            "简称": raw.get("简称", ""),
            "dt": raw["dt"],
            "high": raw["最高价(元)"],
            "low": raw["最低价(元)"],
            "close": raw["收盘价(元)"],
            "pre_close": raw["前收盘价(元)"],
            "pct_return": normalize_percentage(raw["涨跌幅(%)"]),
            "volume": raw["成交量(万股)"],
            "amount": raw["成交金额(万元)"],
            "turnover": normalize_percentage(raw["换手率(%)"]),
            "market_cap": raw["总市值(万元)"],
        }
    )
    events = detect_market_events(df)
    df = pd.concat([df, events], axis=1)

    calendar = sorted(df["dt"].drop_duplicates().tolist())
    calendar_index = pd.DatetimeIndex(calendar)
    missing_stock_days = 0
    active_stock_days = 0
    for _, group in df.groupby("代码", sort=False):
        first = group["dt"].min()
        last = group["dt"].max()
        expected = calendar_index[(calendar_index >= first) & (calendar_index <= last)]
        observed = group["dt"].nunique()
        missing_stock_days += int(len(expected) - observed)
        active_stock_days += int(len(expected))

    derived_return = df["close"] / df["pre_close"] - 1.0
    return_diff = (df["pct_return"] - derived_return).abs()
    audit = {
        "observed_rows": int(len(df)),
        "stocks": int(df["代码"].nunique()),
        "date_min": str(df["dt"].min().date()),
        "date_max": str(df["dt"].max().date()),
        "active_stock_days": active_stock_days,
        "missing_stock_days_between_first_and_last": missing_stock_days,
        "observed_suspended_rows": int(df["suspended"].sum()),
        "observed_limit_up_rows": int(df["limit_up"].sum()),
        "observed_limit_down_rows": int(df["limit_down"].sum()),
        "one_word_limit_rows": int(df["one_word_limit"].sum()),
        "provider_vs_pre_close_return_median_abs_diff": float(return_diff.median()),
        "turnover_missing_rate": round(float(df["turnover"].isna().mean()), 4),
    }
    return df, audit


def apply_sample(
    stock: pd.DataFrame, audit: dict, config: Batch2Config
) -> pd.DataFrame:
    if not config.sample_stocks:
        return stock
    mask = pd.Series(True, index=stock.index)
    if config.start_date:
        mask &= stock["dt"] >= pd.Timestamp(config.start_date)
    if config.end_date:
        mask &= stock["dt"] <= pd.Timestamp(config.end_date)
    eligible_codes = sorted(stock.loc[mask, "代码"].unique())
    sampled_codes = eligible_codes[: config.sample_stocks]
    sampled = stock[stock["代码"].isin(sampled_codes)].copy()
    audit["sampled_rows"] = int(len(sampled))
    audit["sampled_stocks"] = int(sampled["代码"].nunique())
    audit["sample_eligible_stocks"] = int(len(eligible_codes))
    return sampled


def evaluate_regime(
    index: pd.DataFrame,
    full_stock: pd.DataFrame,
    config: Batch2Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    regime = compute_vol_turn_regime(index, full_stock).sort_values("dt")
    idx = index.assign(dt=pd.to_datetime(index["dt"])).set_index("dt")
    regime["close"] = (
        pd.to_numeric(idx["close"], errors="coerce")
        .reindex(pd.to_datetime(regime["dt"]))
        .to_numpy()
    )
    for horizon in REGIME_HORIZONS:
        regime[f"future_index_return_{horizon}d"] = (
            regime["close"].shift(-horizon) / regime["close"] - 1.0
        )

    eval_mask = pd.Series(True, index=regime.index)
    if config.start_date:
        eval_mask &= regime["dt"] >= pd.Timestamp(config.start_date)
    if config.end_date:
        eval_mask &= regime["dt"] <= pd.Timestamp(config.end_date)
    evaluated = regime[eval_mask].copy()

    metric_rows = []
    for horizon in REGIME_HORIZONS:
        ret_col = f"future_index_return_{horizon}d"
        valid = evaluated.dropna(subset=["vol_turn_heat_250", ret_col])
        for feature in REGIME_FEATURES:
            pair = valid[["dt", feature, ret_col]].dropna()
            corr = rank_corr(pair[feature], pair[ret_col]) if len(pair) > 2 else np.nan
            metric_rows.append(
                {
                    "feature": feature,
                    "horizon": horizon,
                    "observations": int(len(pair)),
                    "time_rank_corr": corr,
                    "positive_return_rate": float(
                        (pair[ret_col] > 0).mean()
                    ) if len(pair) else np.nan,
                }
            )
    metrics = pd.DataFrame(metric_rows)

    group_rows = []
    for horizon in REGIME_HORIZONS:
        ret_col = f"future_index_return_{horizon}d"
        for quadrant, group in evaluated.dropna(subset=[ret_col]).groupby(
            "regime_quadrant", sort=True
        ):
            group_rows.append(
                {
                    "dimension": "quadrant",
                    "label": quadrant,
                    "horizon": horizon,
                    "observations": int(len(group)),
                    "mean_return": float(group[ret_col].mean()),
                    "positive_rate": float((group[ret_col] > 0).mean()),
                }
            )
        for feature in ("vt_kernel_250", "vol_turn_heat_250"):
            valid = evaluated.dropna(subset=[feature, ret_col]).copy()
            if valid.empty or valid[feature].nunique() < 3:
                continue
            valid["tercile"] = pd.qcut(
                valid[feature].rank(method="first"), 3, labels=False
            )
            for tercile, group in valid.groupby("tercile", sort=True):
                group_rows.append(
                    {
                        "dimension": feature,
                        "label": f"tercile_{int(tercile) + 1}",
                        "horizon": horizon,
                        "observations": int(len(group)),
                        "mean_return": float(group[ret_col].mean()),
                        "positive_rate": float((group[ret_col] > 0).mean()),
                    }
                )
    groups = pd.DataFrame(group_rows)
    return regime, metrics, groups


def existing_regime_correlations(regime: pd.DataFrame) -> pd.DataFrame:
    path = ROOT / "factor_cache" / "market_state_vector.csv"
    if not path.exists():
        return pd.DataFrame(
            columns=["feature", "existing_feature", "spearman_corr", "observations"]
        )
    try:
        state = pd.read_csv(path, encoding="utf-8-sig")
        state["dt"] = pd.to_datetime(state["dt"], errors="coerce")
        merged = regime.merge(state, on="dt", how="inner")
        existing_cols = [col for col in state.columns if col != "dt"]
        rows = []
        for feature in REGIME_FEATURES:
            for existing in existing_cols:
                pair = merged[[feature, existing]].dropna()
                if len(pair) < 100 or pair[feature].nunique() < 2:
                    continue
                rows.append(
                    {
                        "feature": feature,
                        "existing_feature": existing,
                        "spearman_corr": rank_corr(pair[feature], pair[existing]),
                        "observations": int(len(pair)),
                    }
                )
        result = pd.DataFrame(rows)
        if result.empty:
            return result
        return result.reindex(
            result["spearman_corr"].abs().sort_values(ascending=False).index
        )
    except Exception as exc:
        print(f"[regime-cache] Skip correlation: {type(exc).__name__}: {exc}")
        return pd.DataFrame(
            columns=["feature", "existing_feature", "spearman_corr", "observations"]
        )


def write_report(
    path: Path,
    config: Batch2Config,
    audit: dict,
    evaluation_audit: dict,
    metrics: pd.DataFrame,
    regime_metrics: pd.DataFrame,
    regime_groups: pd.DataFrame,
    existing_corr: pd.DataFrame,
    output_files: dict[str, str],
) -> None:
    ranked = metrics.copy()
    if not ranked.empty:
        ranked["abs_icir"] = ranked["rank_icir"].abs()
        ranked = ranked.sort_values("abs_icir", ascending=False).head(15)
    quadrant = regime_groups[
        (regime_groups["dimension"] == "quadrant") & (regime_groups["horizon"] == 5)
    ]
    heat = regime_groups[
        (regime_groups["dimension"] == "vol_turn_heat_250")
        & (regime_groups["horizon"] == 5)
    ]
    strongest_regime = existing_corr.head(15)
    lines = [
        "# 第二批研报因子实验报告",
        "",
        f"- universe: `{config.universe}`",
        f"- lab evaluation window: `{config.start_date} ~ {config.end_date}`",
        f"- observed rows/stocks: `{audit['observed_rows']} / {audit['stocks']}`",
        f"- quote coverage: `{audit['date_min']} ~ {audit['date_max']}`",
        f"- missing stock-days between each stock's first/last observation: `{audit['missing_stock_days_between_first_and_last']}`",
        f"- observed limit up/down/one-word: `{audit['observed_limit_up_rows']} / {audit['observed_limit_down_rows']} / {audit['one_word_limit_rows']}`",
        f"- evaluation rows/dates: `{evaluation_audit['evaluation_rows']} / {evaluation_audit['evaluation_dates']}`",
        f"- future 1/3/5d valid rates: `{evaluation_audit['future_valid_rates']}`",
        "",
        "## 口径",
        "",
        "- 价格结构、振幅和未来收益均使用同一张前复权行情表的 OHLC/close；涨跌停识别使用提供商 `涨跌幅(%)`，并按板块和创业板 2020-08-24 规则切换阈值。",
        "- T 日信号剔除停牌、涨停和跌停；T+h 收益要求 T+1 至 T+h 在市场日历上均有可交易行情，任何停牌缺口置 NaN。",
        "- STR 使用 `|r_i-r_m|/(|r_i|+|r_m|+0.1)`、`delta=0.7` 的截面凸性排名权重，并与个股收益做 20 日协方差；协方差样本剔除触板和停牌。",
        "- 振幅 `high/low-1`；价格状态为当日收盘价在过去 20 个有效交易日内的滚动分位。lambda 沿用原始代码的 rank 阈值：`lam20` 表示 rank>=20%（约高价态 80%），`lam60` 表示 rank>=60%（高价态 40%）。",
        "- regime 的市场换手率按 `sum(amount)/sum(total market cap)` 聚合；波动率为 250 日年化收益标准差，z-score 只用 T-1 及以前 expanding 历史。",
        "",
        "## 个股因子指标",
        "",
        markdown_table(ranked),
        "",
        "## 5日 regime 分组",
        "",
        markdown_table(quadrant),
        "",
        "### heat 三分组",
        "",
        markdown_table(heat),
        "",
        "## regime 时间序列相关性",
        "",
        markdown_table(regime_metrics),
        "",
        "## 与现有市场状态向量最强相关",
        "",
        markdown_table(strongest_regime) if not strongest_regime.empty else "不可用。",
        "",
        "## 输出文件",
        "",
    ]
    for key, value in output_files.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "本实验室不修改生产 factor cache、模型权重或预测输出。",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config: Batch2Config) -> None:
    full_stock, audit = load_stock_data(_stock_path(config.universe))
    index = load_index_data_batch2(_index_path(config.universe))
    print(f"[data] {audit}")

    # Regime turnover is computed before sampling so smoke runs still use the
    # full universe's market-level information.
    regime, regime_metrics, regime_groups = evaluate_regime(index, full_stock, config)
    stock = apply_sample(full_stock, audit, config)

    factor_frame = compute_custom_research_factors_batch2(stock, index)
    data = stock.merge(factor_frame, on=["dt", "代码"], how="left", validate="one_to_one")
    data = data.sort_values(["代码", "dt"], kind="stable").reset_index(drop=True)
    data = add_calendar_future_returns(
        data,
        pd.to_datetime(index["dt"]).sort_values(),
        horizons=HOLDING_PERIODS,
    )

    if config.neutralize:
        data, neutralization_stats = neutralize_factors(
            data, list(RESEARCH_FACTORS_BATCH2)
        )
        print(f"[neutralize] {neutralization_stats}")

    valid = data["signal_tradable"].copy()
    if config.exclude_st:
        valid &= ~data["简称"].fillna("").str.upper().str.contains("ST", na=False)
    if config.exclude_limit:
        valid &= ~(data["limit_up"] | data["limit_down"])
    future_valid = {
        horizon: float(data[f"future_return_{horizon}d"].notna().mean())
        for horizon in HOLDING_PERIODS
    }
    for horizon in HOLDING_PERIODS:
        valid &= data[f"future_return_{horizon}d"].notna()

    eval_mask = pd.Series(True, index=data.index)
    if config.start_date:
        eval_mask &= data["dt"] >= pd.Timestamp(config.start_date)
    if config.end_date:
        eval_mask &= data["dt"] <= pd.Timestamp(config.end_date)
    eval_data = data[eval_mask & valid].copy()

    metric_rows = [
        evaluate_metric(
            eval_data,
            factor,
            horizon,
            min_stocks=config.min_stocks,
            quantiles=config.quantiles,
        )
        for factor in RESEARCH_FACTORS_BATCH2
        for horizon in HOLDING_PERIODS
    ]
    metrics = pd.DataFrame(metric_rows)
    factor_corr = eval_data[list(RESEARCH_FACTORS_BATCH2)].rank().corr().round(3)
    existing_corr = existing_factor_correlations(
        eval_data[["dt", "代码"] + list(RESEARCH_FACTORS_BATCH2)],
        load_existing_cache(config.universe, config.start_date, config.end_date),
    )
    regime_corr = existing_regime_correlations(regime)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": config.output_dir / "factor_metrics.csv",
        "quantile_returns": config.output_dir / "factor_quantile_returns.csv",
        "factor_correlation": config.output_dir / "factor_correlation.csv",
        "existing_factor_correlation": config.output_dir
        / "existing_factor_correlation.csv",
        "factor_values": config.output_dir / "factor_values.parquet",
        "regime_daily": config.output_dir / "market_regime_batch2.csv",
        "regime_metrics": config.output_dir / "regime_metrics.csv",
        "regime_group_returns": config.output_dir / "regime_group_returns.csv",
        "regime_existing_correlation": config.output_dir
        / "regime_existing_correlation.csv",
        "meta": config.output_dir / "run_meta.json",
        "report": config.output_dir / "report.md",
    }
    metrics.to_csv(paths["metrics"], index=False, encoding="utf-8-sig")
    factor_corr.to_csv(paths["factor_correlation"], encoding="utf-8-sig")
    existing_corr.to_csv(
        paths["existing_factor_correlation"], index=False, encoding="utf-8-sig"
    )
    regime.to_csv(paths["regime_daily"], index=False, encoding="utf-8-sig")
    regime_metrics.to_csv(paths["regime_metrics"], index=False, encoding="utf-8-sig")
    regime_groups.to_csv(
        paths["regime_group_returns"], index=False, encoding="utf-8-sig"
    )
    regime_corr.to_csv(
        paths["regime_existing_correlation"], index=False, encoding="utf-8-sig"
    )

    quantile_rows = []
    for factor in RESEARCH_FACTORS_BATCH2:
        valid_factor = eval_data.dropna(subset=[factor])
        for dt, group in valid_factor.groupby("dt"):
            if group[factor].nunique() < config.quantiles:
                continue
            labels = pd.qcut(
                group[factor].rank(method="first"), config.quantiles, labels=False
            )
            for quantile, ret in zip(labels, group["future_return_1d"]):
                quantile_rows.append(
                    {
                        "factor": factor,
                        "dt": dt,
                        "quantile": int(quantile),
                        "return_1d": float(ret),
                    }
                )
    pd.DataFrame(quantile_rows).to_csv(
        paths["quantile_returns"], index=False, encoding="utf-8-sig"
    )

    output_columns = [
        "dt",
        "代码",
        "简称",
        *RESEARCH_FACTORS_BATCH2,
        "limit_up",
        "limit_down",
        "one_word_limit",
        "suspended",
        "signal_tradable",
        *[f"future_return_{h}d" for h in HOLDING_PERIODS],
    ]
    try:
        data[output_columns].to_parquet(paths["factor_values"], index=False)
    except Exception as exc:
        paths["factor_values"] = paths["factor_values"].with_suffix(".csv")
        data[output_columns].to_csv(
            paths["factor_values"], index=False, encoding="utf-8-sig"
        )
        print(f"[output] Parquet unavailable ({exc}); wrote CSV instead.")

    evaluation_audit = {
        "evaluation_rows": int(len(eval_data)),
        "evaluation_dates": int(eval_data["dt"].nunique()),
        "future_valid_rates": {
            f"{h}d": round(rate, 4) for h, rate in future_valid.items()
        },
    }
    meta = {
        "config": asdict(config),
        "data_audit": audit,
        "evaluation_audit": evaluation_audit,
        "neutralized": config.neutralize,
    }
    paths["meta"].write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    output_files = {
        key: str(value.relative_to(ROOT)) if value.is_relative_to(ROOT) else str(value)
        for key, value in paths.items()
    }
    write_report(
        paths["report"],
        config,
        audit,
        evaluation_audit,
        metrics,
        regime_metrics,
        regime_groups,
        regime_corr,
        output_files,
    )
    print(f"[done] {config.output_dir}")
    print(metrics.sort_values("rank_icir", key=np.abs, ascending=False).head(12).to_string(index=False))


def parse_args() -> Batch2Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--universe", default="csi300", choices=["csi300", "csi500", "csi1000"]
    )
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default=None)
    parser.add_argument(
        "--output-root", default=str(ROOT / "data" / "research_factor_lab_batch2")
    )
    parser.add_argument("--no-neutralize", action="store_true")
    parser.add_argument("--include-st", action="store_true")
    parser.add_argument("--include-limit", action="store_true")
    parser.add_argument("--min-stocks", type=int, default=30)
    parser.add_argument("--quantiles", type=int, default=10)
    parser.add_argument("--sample-stocks", type=int, default=None)
    args = parser.parse_args()
    return Batch2Config(
        universe=args.universe,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=Path(args.output_root) / args.universe,
        neutralize=not args.no_neutralize,
        exclude_st=not args.include_st,
        exclude_limit=not args.include_limit,
        min_stocks=args.min_stocks,
        quantiles=args.quantiles,
        sample_stocks=args.sample_stocks,
    )


if __name__ == "__main__":
    run(parse_args())
