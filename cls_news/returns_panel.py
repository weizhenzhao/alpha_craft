"""从个股日涨跌幅聚合行业收益；宏观使用中证800官方涨跌幅。"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 宏观新闻对齐目标：中证800（000906.SH）
DEFAULT_MACRO_INDEX = "000906.SH"

MACRO_INDICES: dict[str, dict[str, object]] = {
    DEFAULT_MACRO_INDEX: {
        "name": "中证800",
        "code": "000906.SH",
    },
}


def _parse_pct_value(val: object) -> float:
    if pd.isna(val):
        return float("nan")
    s = str(val).strip().replace("%", "").replace(",", "")
    if not s:
        return float("nan")
    return float(s)


class EntityReturnSeries:
    """实体（行业名 / 指数 id）→ 按交易日排序的涨跌幅序列。"""

    def __init__(self, series: Dict[str, Tuple[np.ndarray, np.ndarray]]):
        self._series = series

    def return_for_bucket(
        self, key: str, news_date: pd.Timestamp, time_bucket: str = ""
    ) -> Tuple[float, object]:
        ser = self._series.get(key)
        if ser is None:
            return float("nan"), pd.NaT
        dates, pcts = ser
        pub = np.datetime64(news_date.to_pydatetime().date(), "D")
        if time_bucket in ("盘前", "盘中"):
            pos = int(np.searchsorted(dates, pub, side="left"))
        else:
            pos = int(np.searchsorted(dates, pub, side="right"))
        if pos >= len(dates):
            return float("nan"), pd.NaT
        return float(pcts[pos]), pd.Timestamp(dates[pos])


def load_code_industry(mb_csv: str | pd.PathLike) -> dict[str, str]:
    df = pd.read_csv(mb_csv, usecols=["代码", "所属同花顺全球行业"])
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        code = str(row["代码"]).strip()
        ind = row["所属同花顺全球行业"]
        if code and pd.notna(ind):
            out[code] = str(ind).strip()
    return out


def load_macro_index_panel(
    index_path: str | Path,
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    *,
    lookback_days: int = 15,
    forward_days: int = 15,
) -> EntityReturnSeries:
    """从中证800指数日频（jq csv 或 iFinD xlsx）加载日涨跌幅序列。"""
    lo = min_date - pd.Timedelta(days=lookback_days)
    hi = max_date + pd.Timedelta(days=forward_days)
    path = Path(index_path)
    if not path.is_file():
        raise FileNotFoundError(f"宏观指数文件不存在: {path}")

    if path.suffix.lower() == ".csv":
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_daily"))
        from jq_common import load_index_daily_csv

        df = load_index_daily_csv(str(lo.date()), str(hi.date()), path)
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.normalize()
        df["pct"] = pd.to_numeric(df["pct_change"], errors="coerce") * 100.0
    else:
        df = pd.read_excel(path, usecols=["交易日期", "涨跌幅"])
        df["trade_date"] = pd.to_datetime(df["交易日期"], errors="coerce").dt.normalize()
        df["pct"] = df["涨跌幅"].map(_parse_pct_value)

    df = df.dropna(subset=["trade_date", "pct"])
    df = df[(df["trade_date"] >= lo) & (df["trade_date"] <= hi)]
    df = df.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    if df.empty:
        logger.warning("中证800 在 %s ~ %s 无有效涨跌幅", lo.date(), hi.date())
        return EntityReturnSeries({})

    dates = np.array(
        [np.datetime64(d.to_pydatetime().date(), "D") for d in df["trade_date"]],
        dtype="datetime64[D]",
    )
    pcts = df["pct"].to_numpy(dtype=np.float64)
    logger.info(
        "中证800 涨跌幅：%d 个交易日（%s ~ %s）← %s",
        len(dates),
        pd.Timestamp(dates[0]).date(),
        pd.Timestamp(dates[-1]).date(),
        path.name,
    )
    return EntityReturnSeries({DEFAULT_MACRO_INDEX: (dates, pcts)})


def load_trading_calendar(
    universe_csv: str | Path,
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    *,
    lookback_days: int = 15,
    forward_days: int = 15,
) -> np.ndarray:
    """从行情大表提取 A 股交易日历（datetime64[D] 升序数组）。"""
    lo = min_date - pd.Timedelta(days=lookback_days)
    hi = max_date + pd.Timedelta(days=forward_days)
    dates: set[pd.Timestamp] = set()
    for chunk in pd.read_csv(
        universe_csv, usecols=["dt"], chunksize=500_000, low_memory=False
    ):
        dt = pd.to_datetime(chunk["dt"], errors="coerce").dt.normalize()
        mask = (dt >= lo) & (dt <= hi)
        dates.update(dt[mask].dropna().unique())
    if not dates:
        return np.array([], dtype="datetime64[D]")
    out = np.array(
        sorted(np.datetime64(d.to_pydatetime().date(), "D") for d in dates),
        dtype="datetime64[D]",
    )
    logger.info(
        "交易日历：%d 天（%s ~ %s）← %s",
        len(out),
        pd.Timestamp(out[0]).date(),
        pd.Timestamp(out[-1]).date(),
        Path(universe_csv).name,
    )
    return out


def build_return_panels(
    universe_csv: str | Path,
    mb_csv: str | Path,
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    *,
    lookback_days: int = 15,
    forward_days: int = 15,
) -> tuple[EntityReturnSeries, EntityReturnSeries]:
    """返回 (行业收益面板, 空指数面板)。宏观指数请用 load_macro_index_panel。"""
    code_industry = load_code_industry(mb_csv)
    lo = min_date - pd.Timedelta(days=lookback_days)
    hi = max_date + pd.Timedelta(days=forward_days)

    # date -> industry -> [pct]
    ind_daily: dict[pd.Timestamp, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    n_rows = 0
    for chunk in pd.read_csv(
        universe_csv,
        usecols=["代码", "dt", "涨跌幅(%)"],
        chunksize=500_000,
        low_memory=False,
    ):
        dt = pd.to_datetime(chunk["dt"], errors="coerce").dt.normalize()
        mask = (dt >= lo) & (dt <= hi)
        chunk = chunk.loc[mask]
        if chunk.empty:
            continue
        n_rows += len(chunk)
        pcts = pd.to_numeric(chunk["涨跌幅(%)"], errors="coerce")
        for code, d, pct in zip(chunk["代码"].astype(str), dt[mask], pcts):
            if pd.isna(pct):
                continue
            industry = code_industry.get(code)
            if industry:
                ind_daily[d][industry].append(float(pct))

    def _to_series(daily: dict) -> EntityReturnSeries:
        entity_raw: dict[str, list[tuple]] = defaultdict(list)
        for d in sorted(daily.keys()):
            d64 = np.datetime64(d.to_pydatetime().date(), "D")
            for entity, vals in daily[d].items():
                if vals:
                    entity_raw[entity].append((d64, float(np.mean(vals))))
        out: dict[str, tuple] = {}
        for entity, items in entity_raw.items():
            items.sort(key=lambda x: x[0])
            out[entity] = (
                np.array([d for d, _ in items], dtype="datetime64[D]"),
                np.array([p for _, p in items], dtype=np.float64),
            )
        return EntityReturnSeries(out)

    industry_panel = _to_series(ind_daily)
    logger.info(
        "收益面板：行业 %d 个，行情行 %d（%s ~ %s）",
        len(industry_panel._series),
        n_rows,
        lo.date(),
        hi.date(),
    )
    return industry_panel, EntityReturnSeries({})


def detect_macro_index(text: str) -> tuple[str, str, list[str]]:
    """宏观新闻统一对齐中证800。"""
    _ = text
    meta = MACRO_INDICES[DEFAULT_MACRO_INDEX]
    return DEFAULT_MACRO_INDEX, str(meta["name"]), []


def entity_series_to_dataframe(
    panel: EntityReturnSeries,
    *,
    entity_col: str = "industry",
) -> pd.DataFrame:
    """将 EntityReturnSeries 展开为日度面板（行业/指数 × 交易日）。"""
    rows: list[dict] = []
    for entity, (dates, pcts) in panel._series.items():
        for d, p in zip(dates, pcts):
            rows.append(
                {
                    entity_col: entity,
                    "trade_date": pd.Timestamp(d),
                    "涨跌幅(%)": float(p),
                }
            )
    if not rows:
        return pd.DataFrame(columns=[entity_col, "trade_date", "涨跌幅(%)"])
    out = pd.DataFrame(rows)
    return (
        out.sort_values([entity_col, "trade_date"])
        .drop_duplicates([entity_col, "trade_date"], keep="last")
        .reset_index(drop=True)
    )
