#!/usr/bin/env python3
"""Generate alpha208.csv, the Alpha191-compatible APB_5d_mean20 factor."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "data_daily"))

try:
    from factor_gen.apb_alpha import APB_ALPHA_NAME, compute_apb_alpha_wide
    from factor_gen.stock_data import stock_data_path
    from jq_common import universe_factor_paths
except ImportError:
    from apb_alpha import APB_ALPHA_NAME, compute_apb_alpha_wide
    from stock_data import stock_data_path
    from universe_factor_paths import universe_factor_paths


def load_stock_panel(data_csv: str | Path) -> pd.DataFrame:
    """Load only the OHLCV fields needed by APB."""
    usecols = ["时间", "代码", "最高价(元)", "最低价(元)", "收盘价(元)", "成交量(万股)"]
    stock = pd.read_csv(data_csv, usecols=usecols, low_memory=False)
    stock["dt"] = pd.to_datetime(stock["时间"], errors="coerce").dt.normalize()
    stock["代码"] = stock["代码"].astype(str).str.strip()
    stock = stock.dropna(subset=["dt", "代码"]).sort_values(
        ["代码", "dt"], kind="stable"
    ).reset_index(drop=True)
    numeric_cols = usecols[2:]
    for col in numeric_cols:
        stock[col] = pd.to_numeric(stock[col], errors="coerce")
    return stock.drop(columns=["时间"])


def main() -> None:
    parser = argparse.ArgumentParser(description="计算 APB_5d_mean20 (alpha208)")
    parser.add_argument("--universe", default=None, help="csi800|csi300|csi500|csi1000")
    parser.add_argument("--data-csv", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--year", type=int, default=pd.Timestamp.now().year)
    parser.add_argument("--date", default=None, help="只输出目标日，使用前 60 个交易日回看")
    parser.add_argument("--lookback-days", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    universe = args.universe or os.environ.get("ALPHA_UNIVERSE", "csi800")
    data_csv = args.data_csv or stock_data_path(str(BASE), universe=universe)
    fp = universe_factor_paths(universe, year=args.year)
    out_dir = args.out_dir or fp["alpha_dir"]
    output = args.output or os.path.join(out_dir, f"{APB_ALPHA_NAME}.csv")
    if os.path.exists(output) and not args.force:
        raise SystemExit(f"输出已存在，未覆盖: {output}（可使用 --force）")

    stock = load_stock_panel(data_csv)
    target_dates = [args.date] if args.date else None
    wide = compute_apb_alpha_wide(
        stock, target_dates=target_dates, lookback_days=args.lookback_days
    )
    os.makedirs(os.path.dirname(output), exist_ok=True)
    wide.to_csv(output)
    valid = wide.stack()
    print(f"APB alpha 已保存: {output}")
    print(
        f"  行数={len(wide)}, 股票数={wide.shape[1]}, 有效观测={len(valid)}, "
        f"日期={wide.index.min()}~{wide.index.max()}"
    )


if __name__ == "__main__":
    main()
