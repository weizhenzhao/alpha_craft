"""合并三 flow 产出：仅以个股为行，行业/宏观按日期左连接。"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from cls_news.column_labels import write_csv_cn
from cls_news.flows import FLOW_PRESETS, FlowPreset
from cls_news.paths import (
    JUDGED_ALL_CSV,
    KEYWORD_ALL_BY_RETURN_CSV,
    KEYWORD_ALL_CSV,
    MATCHED_ALL_CSV,
    SENTIMENT_ALL_CSV,
    STOCK_MB_CSV,
    SUMMARY_ALL_CSV,
)

logger = logging.getLogger(__name__)

FLOW_STOCK = "stock"

# 各模块仅保留情感得分（不含涨跌幅）
PANEL_KEY_COLS = ("代码", "trade_date", "所属同花顺全球行业")
PANEL_STOCK_COLS = ("kw_sentiment_score",)
PANEL_IND_COLS = ("ind_kw_sentiment_score",)
PANEL_MACRO_COLS = ("macro_kw_sentiment_score",)

NEWS_KEY_COLS = ("news_id", "publish_date", "code", "所属同花顺全球行业")
NEWS_STOCK_JUDGED_COLS = ("keyword_sentiment",)
NEWS_STOCK_MATCHED_COLS = ("score",)
NEWS_IND_COLS = ("ind_kw_sentiment_score",)
NEWS_MACRO_COLS = ("macro_kw_sentiment_score",)


def _read_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        logger.warning("跳过（文件不存在）: %s", path)
        return None
    return pd.read_csv(path, low_memory=False)


def _load_code_industry(mb_csv: Path) -> pd.DataFrame:
    mb = pd.read_csv(mb_csv, usecols=["代码", "所属同花顺全球行业"])
    mb["代码"] = mb["代码"].astype(str)
    return mb.dropna(subset=["所属同花顺全球行业"]).drop_duplicates("代码", keep="last")


def _load_industry_panel(path: Path) -> pd.DataFrame:
    df = _read_if_exists(path)
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.normalize()
    return out


def _load_macro_panel(path: Path) -> pd.DataFrame:
    df = _read_if_exists(path)
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.normalize()
    if len(out["index_id"].astype(str).unique()) > 1:
        out = out.sort_values("index_id").drop_duplicates("trade_date", keep="first")
    return out.drop(columns=["index_id", "index_name"], errors="ignore")


def _pick_columns(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    keep = [c for c in cols if c in df.columns]
    return df[keep]


def _join_ind_slim(
    out: pd.DataFrame,
    ind_panel: pd.DataFrame,
    *,
    kw_left: list[str],
    kw_date: pd.Series,
) -> pd.DataFrame:
    if ind_panel.empty:
        return out
    ind_kw = ind_panel[["industry", "trade_date", "kw_sentiment_score"]].rename(
        columns={"kw_sentiment_score": "ind_kw_sentiment_score", "trade_date": "_kw_date"}
    )
    merged = out.copy()
    merged["_kw_date"] = kw_date
    merged = merged.merge(
        ind_kw,
        left_on=[*kw_left, "_kw_date"],
        right_on=["industry", "_kw_date"],
        how="left",
    )
    return merged.drop(columns=["industry", "_kw_date"], errors="ignore")


def _join_macro_slim(
    out: pd.DataFrame,
    macro_panel: pd.DataFrame,
    *,
    kw_date: pd.Series,
) -> pd.DataFrame:
    if macro_panel.empty:
        return out
    merged = out.copy()
    merged["_kw_date"] = kw_date
    macro_kw = macro_panel[["trade_date", "kw_sentiment_score"]].rename(
        columns={"kw_sentiment_score": "macro_kw_sentiment_score", "trade_date": "_kw_date"}
    )
    merged = merged.merge(macro_kw, on="_kw_date", how="left")
    return merged.drop(columns=["_kw_date"], errors="ignore")


def _join_ind_panel_slim(out: pd.DataFrame, ind_panel: pd.DataFrame) -> pd.DataFrame:
    if ind_panel.empty:
        return out
    ind_feat = ind_panel[["industry", "trade_date", "kw_sentiment_score"]].rename(
        columns={"kw_sentiment_score": "ind_kw_sentiment_score"}
    )
    merged = out.merge(
        ind_feat,
        left_on=["所属同花顺全球行业", "trade_date"],
        right_on=["industry", "trade_date"],
        how="left",
    )
    return merged.drop(columns=["industry"], errors="ignore")


def _join_macro_panel_slim(out: pd.DataFrame, macro_panel: pd.DataFrame) -> pd.DataFrame:
    if macro_panel.empty:
        return out
    macro_feat = macro_panel[["trade_date", "kw_sentiment_score"]].rename(
        columns={"kw_sentiment_score": "macro_kw_sentiment_score"}
    )
    return out.merge(macro_feat, on="trade_date", how="left")


def _slim_news_df(df: pd.DataFrame, *, stock_cols: tuple[str, ...]) -> pd.DataFrame:
    cols = [*NEWS_KEY_COLS, *stock_cols, *NEWS_IND_COLS, *NEWS_MACRO_COLS]
    return _pick_columns(df, tuple(cols))


def _ensure_industry(stock: pd.DataFrame, mb_csv: Path) -> pd.DataFrame:
    out = stock.copy()
    if "code" in out.columns:
        out["code"] = out["code"].astype(str)
    if "所属同花顺全球行业" not in out.columns or out["所属同花顺全球行业"].isna().mean() > 0.5:
        mb = _load_code_industry(mb_csv)
        out = out.merge(mb, on="code", how="left", suffixes=("", "_mb"))
        if "所属同花顺全球行业_mb" in out.columns:
            out["所属同花顺全球行业"] = out["所属同花顺全球行业"].fillna(out["所属同花顺全球行业_mb"])
            out = out.drop(columns=["所属同花顺全球行业_mb"])
    return out


def enrich_stock_with_ind_macro(
    stock: pd.DataFrame,
    *,
    ind_panel: pd.DataFrame,
    macro_panel: pd.DataFrame,
    mb_csv: Path = STOCK_MB_CSV,
    kw_date_col: str = "publish_date",
) -> pd.DataFrame:
    """个股行 + 行业/宏观情感得分（按发布日左连接）。"""
    out = _ensure_industry(stock, mb_csv)
    kw_date = pd.to_datetime(out.get(kw_date_col), errors="coerce").dt.normalize()
    out = _join_ind_slim(out, ind_panel, kw_left=["所属同花顺全球行业"], kw_date=kw_date)
    out = _join_macro_slim(out, macro_panel, kw_date=kw_date)
    return out


def _stock_preset(presets: dict[str, FlowPreset]) -> FlowPreset:
    return presets["stock"]


def merge_matched(
    presets: dict[str, FlowPreset] | None = None,
    *,
    mb_csv: Path = STOCK_MB_CSV,
) -> Path:
    presets = presets or FLOW_PRESETS
    stock = _read_if_exists(_stock_preset(presets).matched_csv)
    if stock is None or stock.empty:
        raise SystemExit("无可合并的个股 matched CSV")

    ind = _load_industry_panel(presets["industry"].sentiment_panel_csv)
    macro = _load_macro_panel(presets["macro"].sentiment_panel_csv)
    out = enrich_stock_with_ind_macro(stock, ind_panel=ind, macro_panel=macro, mb_csv=mb_csv)
    out = _slim_news_df(out, stock_cols=NEWS_STOCK_MATCHED_COLS)

    MATCHED_ALL_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_csv_cn(out, MATCHED_ALL_CSV)
    logger.info("合并 matched（仅个股+行业/宏观列）: %d 行 → %s", len(out), MATCHED_ALL_CSV)
    return MATCHED_ALL_CSV


def merge_judged(
    presets: dict[str, FlowPreset] | None = None,
    *,
    mb_csv: Path = STOCK_MB_CSV,
) -> Path:
    presets = presets or FLOW_PRESETS
    stock = _read_if_exists(_stock_preset(presets).judged_csv)
    if stock is None or stock.empty:
        raise SystemExit("无可合并的个股 judged CSV")

    ind = _load_industry_panel(presets["industry"].sentiment_panel_csv)
    macro = _load_macro_panel(presets["macro"].sentiment_panel_csv)
    out = enrich_stock_with_ind_macro(stock, ind_panel=ind, macro_panel=macro, mb_csv=mb_csv)
    out = _slim_news_df(out, stock_cols=NEWS_STOCK_JUDGED_COLS)

    write_csv_cn(out, JUDGED_ALL_CSV)
    logger.info("合并 judged（仅个股+行业/宏观列）: %d 行 → %s", len(out), JUDGED_ALL_CSV)
    return JUDGED_ALL_CSV


def merge_summaries(presets: dict[str, FlowPreset] | None = None) -> Path:
    """合并 summary 仅保留个股 flow。"""
    presets = presets or FLOW_PRESETS
    src = _stock_preset(presets).summary_csv
    if not src.is_file():
        raise SystemExit(f"无可合并的个股 summary: {src}")
    df = pd.read_csv(src)
    df.insert(0, "flow", FLOW_STOCK)
    write_csv_cn(df, SUMMARY_ALL_CSV)
    logger.info("合并 summary（仅个股）: %d 行 → %s", len(df), SUMMARY_ALL_CSV)
    return SUMMARY_ALL_CSV


def merge_keywords(presets: dict[str, FlowPreset] | None = None) -> tuple[Path, Path | None]:
    """合并 keywords 仅保留个股 flow。"""
    presets = presets or FLOW_PRESETS
    src = _stock_preset(presets).keyword_output
    if not src.is_file():
        raise SystemExit(f"无可合并的个股 keywords: {src}")

    df = pd.read_csv(src)
    df.insert(0, "flow", FLOW_STOCK)
    write_csv_cn(df, KEYWORD_ALL_CSV)
    logger.info("合并 keywords（仅个股）: %d 行 → %s", len(df), KEYWORD_ALL_CSV)

    by_ret_src = src.with_name(src.stem + "_by_return" + src.suffix)
    by_return_path: Path | None = None
    if by_ret_src.is_file():
        df_ret = pd.read_csv(by_ret_src)
        df_ret.insert(0, "flow", FLOW_STOCK)
        write_csv_cn(df_ret, KEYWORD_ALL_BY_RETURN_CSV)
        logger.info("合并 keywords by_return（仅个股）: %d 行 → %s", len(df_ret), KEYWORD_ALL_BY_RETURN_CSV)
        by_return_path = KEYWORD_ALL_BY_RETURN_CSV
    return KEYWORD_ALL_CSV, by_return_path


def merge_sentiment_panel_wide(
    presets: dict[str, FlowPreset] | None = None,
    *,
    mb_csv: Path = STOCK_MB_CSV,
) -> Path:
    """个股×交易日为基表，左连接行业与宏观情感得分。"""
    presets = presets or FLOW_PRESETS
    stock_path = presets["stock"].sentiment_panel_csv
    stock = _read_if_exists(stock_path)
    if stock is None or stock.empty:
        raise SystemExit(f"无可合并的个股 panel: {stock_path}")

    out = stock.copy()
    out["代码"] = out["代码"].astype(str)
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.normalize()
    out = _pick_columns(out, ("代码", "trade_date", "kw_sentiment_score"))

    mb = _load_code_industry(mb_csv)
    out = out.merge(mb, on="代码", how="left")

    ind = _load_industry_panel(presets["industry"].sentiment_panel_csv)
    out = _join_ind_panel_slim(out, ind)

    macro = _load_macro_panel(presets["macro"].sentiment_panel_csv)
    out = _join_macro_panel_slim(out, macro)

    out = _pick_columns(
        out,
        (*PANEL_KEY_COLS, *PANEL_STOCK_COLS, *PANEL_IND_COLS, *PANEL_MACRO_COLS),
    )

    SENTIMENT_ALL_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_csv_cn(out, SENTIMENT_ALL_CSV)
    logger.info("合并 sentiment panel（仅个股行）: %d 行 → %s", len(out), SENTIMENT_ALL_CSV)
    return SENTIMENT_ALL_CSV


def merge_sentiment_panels(presets: dict[str, FlowPreset] | None = None) -> Path:
    return merge_sentiment_panel_wide(presets)


def merge_all(presets: dict[str, FlowPreset] | None = None) -> dict[str, Path]:
    """合并全部产出：行粒度均为个股，行业/宏观为横向字段。"""
    paths: dict[str, Path] = {}
    paths["matched"] = merge_matched(presets)
    paths["judged"] = merge_judged(presets)
    paths["summary"] = merge_summaries(presets)
    kw, kw_ret = merge_keywords(presets)
    paths["keywords"] = kw
    if kw_ret:
        paths["keywords_by_return"] = kw_ret
    paths["sentiment_panel"] = merge_sentiment_panel_wide(presets)
    return paths
