#!/usr/bin/env python3
"""Re-test AMP (alpha209) and COIN_TEAM (alpha210) with the daily cross-section
methodology that now matches production (daily Spearman averaged over days).

复用 run_research_factor_lab 的评估件：逐日 RankIC/ICIR、行业+市值中性化、
以及新逐日口径 existing_factor_correlations。
"""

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

from factor_gen.amp_alpha import AMP_EXPRESSION, compute_amp_alpha  # noqa: E402
from factor_gen.run_research_factor_lab import (  # noqa: E402
    add_future_returns,
    evaluate_metric,
    existing_factor_correlations,
    load_existing_cache,
    neutralize_factors,
)

COIN_TEAM = "alpha210_coin_team"


def load_raw(universe: str) -> pd.DataFrame:
    path = ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_stock_daily.csv"
    usecols = [
        "代码", "简称", "时间", "开盘价(元)", "最高价(元)", "最低价(元)",
        "收盘价(元)", "成交量(万股)", "成交金额(万元)", "涨跌幅(%)", "换手率(%)",
        "总市值(万元)",
    ]
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, usecols=usecols)
    raw["代码"] = raw["代码"].astype(str).str.strip()
    raw["dt"] = pd.to_datetime(raw["时间"], errors="coerce").dt.normalize()
    raw = raw.dropna(subset=["dt", "代码"])
    raw = raw.sort_values(["代码", "dt"], kind="stable").reset_index(drop=True)
    for col in usecols[3:]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    return raw


def load_benchmark(universe: str) -> pd.DataFrame:
    path = ROOT / "data" / f"{universe}_jq" / f"{universe}_jq_index_daily.csv"
    idx = pd.read_csv(path, encoding="utf-8-sig")
    idx["dt"] = pd.to_datetime(idx["trade_date"], errors="coerce").dt.normalize()
    idx = idx.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt")
    for col in ("open", "close"):
        idx[col] = pd.to_numeric(idx[col], errors="coerce")
    return idx.set_index("dt")[["open", "close"]]


def compute_coin_team(raw: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "Alpha_old"))
    from alphas191 import Alphas191  # noqa: PLC0415

    panel_cols = {
        "开盘价(元)": "open",
        "最高价(元)": "high",
        "最低价(元)": "low",
        "收盘价(元)": "close",
        "成交量(万股)": "volume",
        "成交金额(万元)": "amount",
        "换手率(%)": "turnover",
    }
    market_dates = pd.DatetimeIndex(sorted(raw["dt"].unique()))
    codes = sorted(raw["代码"].unique())
    wide: dict[str, pd.DataFrame] = {}
    for src, dst in panel_cols.items():
        wide[dst] = (
            raw.pivot(index="dt", columns="代码", values=src)
            .reindex(index=market_dates, columns=codes)
            .sort_index()
        )
        if dst in ("turnover",):
            wide[dst] = wide[dst] / 100.0  # 小数形式
    wide["vwap"] = (wide["amount"] / wide["volume"].replace(0, np.nan)).astype(float)
    wide["pctChg"] = wide["close"].pct_change(fill_method=None)
    wide["benchmark_open"] = bench["open"].reindex(market_dates)
    wide["benchmark_close"] = bench["close"].reindex(market_dates)

    print(f"[coin_team] panel {len(market_dates)} days x {len(codes)} codes, computing alpha210 ...")
    factor = Alphas191(wide).alpha210()

    long = factor.stack().rename(COIN_TEAM).reset_index()
    long.columns = ["dt", "代码", COIN_TEAM]
    long["dt"] = pd.to_datetime(long["dt"]).dt.normalize()
    return long


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", default="csi300")
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default=None)
    args = parser.parse_args()

    universe, start_date = args.universe, args.start_date
    out_dir = ROOT / "data" / "rerun_amp_coin_team" / universe
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(universe)
    bench = load_benchmark(universe)
    print(f"[data] rows={len(raw)} stocks={raw['代码'].nunique()} "
          f"range={raw['dt'].min().date()}~{raw['dt'].max().date()}")

    # --- AMP (alpha209)：原始列名输入 ---
    amp = compute_amp_alpha(raw)
    amp = amp.rename(columns={AMP_EXPRESSION: "amp_ideal_20_lam6"})

    # --- COIN_TEAM (alpha210) ---
    coin = compute_coin_team(raw, bench)

    factors = amp.merge(coin, on=["dt", "代码"], how="outer")
    factor_cols = ["amp_ideal_20_lam6", COIN_TEAM]

    base = raw.rename(
        columns={
            "开盘价(元)": "open", "最高价(元)": "high", "最低价(元)": "low",
            "收盘价(元)": "close", "总市值(万元)": "market_cap",
        }
    )[["dt", "代码", "简称", "open", "high", "low", "close", "market_cap"]]
    base = base[(base[["high", "low", "close"]] > 0).all(axis=1)]
    data = base.merge(factors, on=["dt", "代码"], how="left")
    data = data.sort_values(["代码", "dt"], kind="stable").reset_index(drop=True)
    data = add_future_returns(data)

    data, nstats = neutralize_factors(data, factor_cols)
    print(f"[neutralize] {nstats}")

    signal_return = data.groupby("代码")["close"].pct_change(fill_method=None)
    valid = ~data["简称"].fillna("").str.upper().str.contains("ST", na=False)
    valid &= signal_return.abs() < 0.095
    for horizon in (1, 3, 5):
        valid &= data[f"future_return_{horizon}d"].notna()

    mask = data["dt"] >= pd.Timestamp(start_date)
    if args.end_date:
        mask &= data["dt"] <= pd.Timestamp(args.end_date)
    eval_data = data[mask & valid].copy()
    print(f"[eval] rows={len(eval_data)} days={eval_data['dt'].nunique()}")

    metric_rows = [
        evaluate_metric(eval_data, f, h, min_stocks=30, quantiles=10)
        for f in factor_cols
        for h in (1, 3, 5)
    ]
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "factor_metrics.csv", index=False, encoding="utf-8-sig")

    cache = load_existing_cache(universe, start_date, args.end_date)
    existing_corr = existing_factor_correlations(
        eval_data[["dt", "代码"] + factor_cols], cache
    )
    existing_corr.to_csv(
        out_dir / "existing_factor_correlation.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "universe": universe,
        "start_date": start_date,
        "end_date": args.end_date,
        "evaluation_rows": int(len(eval_data)),
        "evaluation_days": int(eval_data["dt"].nunique()),
        "metrics": metrics.to_dict(orient="records"),
        "top_existing_corr": existing_corr.head(10).to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))
    print("\n=== 与现有因子池最强相关（逐日口径）===")
    print(existing_corr.head(10).to_string(index=False))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()