"""从 jqdata 分钟 CSV 构造 backtrader PandasData。"""

from __future__ import annotations

from pathlib import Path

import backtrader as bt
import pandas as pd


def load_minute_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "时间" in df.columns:
        df = df.rename(columns={"时间": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def stock_minute_bars(
    day_df: pd.DataFrame,
    jq_code: str,
    *,
    before_time: str = "10:30",
    include_after_cutoff: bool = False,
) -> pd.DataFrame:
    """单只股票单日分钟线，默认截到 cutoff 时刻（含）。"""
    sub = day_df[day_df["code"].astype(str) == jq_code].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values("datetime")
    cutoff = pd.Timestamp(before_time).time()
    if include_after_cutoff:
        return sub
    mask = sub["datetime"].dt.time <= cutoff
    return sub.loc[mask].reset_index(drop=True)


def minute_to_bt_feed(df: pd.DataFrame) -> bt.feeds.PandasData:
    """OHLCV DataFrame → backtrader PandasData（datetime 索引）。"""
    if df.empty:
        raise ValueError("empty minute bars")
    work = df.set_index("datetime").sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["open", "high", "low", "close"])
    return bt.feeds.PandasData(
        dataname=work,
        datetime=None,
        open="open",
        high="high",
        low="low",
        close="close",
        volume="volume",
        openinterest=-1,
    )
