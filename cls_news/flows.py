"""财联社新闻分析流水线预设：个股 / 行业政策 / 宏观海外。

- stock：新闻 × 个股（match_main_business.py）
- industry：新闻 × 同花顺全球行业板块（match_industry.py）
- macro：新闻 × 大盘指数代理（match_macro.py，非个股）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cls_news.paths import (
    DATA_DIR,
    JUDGED_CSV,
    KEYWORD_OUTPUT,
    MATCHED_CSV,
    SENTIMENT_INDUSTRY_CSV,
    SENTIMENT_MACRO_CSV,
    SENTIMENT_MARKET_CSV,
    SUMMARY_CSV,
)


@dataclass(frozen=True)
class FlowPreset:
    """单条流水线的默认参数与产出路径。"""

    key: str
    label: str
    scope: str
    match_script: str
    match_label: str
    matched_csv: Path
    keyword_output: Path
    judged_csv: Path
    summary_csv: Path
    attach_script: str | None
    sentiment_panel_csv: Path | None
    top_k: int
    min_score: float
    min_terms: int
    max_df_ratio: float
    breadth_power: float
    no_industry: bool = False


def _paths(stem: str) -> tuple[Path, Path, Path, Path]:
    return (
        DATA_DIR / f"cls_news_{stem}.csv",
        DATA_DIR / f"cls_keyword_analysis_{stem}.csv",
        DATA_DIR / f"cls_keyword_sentiment_judged_{stem}.csv",
        DATA_DIR / f"cls_keyword_sentiment_next_day_summary_{stem}.csv",
    )


_STOCK_MATCHED, _STOCK_KW, _STOCK_JUDGED, _STOCK_SUM = (
    MATCHED_CSV,
    KEYWORD_OUTPUT,
    JUDGED_CSV,
    SUMMARY_CSV,
)
_IND_MATCHED, _IND_KW, _IND_JUDGED, _IND_SUM = _paths("industry")
_MACRO_MATCHED, _MACRO_KW, _MACRO_JUDGED, _MACRO_SUM = _paths("macro")

FLOW_PRESETS: dict[str, FlowPreset] = {
    "stock": FlowPreset(
        key="stock",
        label="个股",
        scope="个股",
        match_script="match_main_business.py",
        match_label="倒排索引关联个股 + 涨跌幅",
        matched_csv=_STOCK_MATCHED,
        keyword_output=_STOCK_KW,
        judged_csv=_STOCK_JUDGED,
        summary_csv=_STOCK_SUM,
        attach_script="attach_sentiment_to_market.py",
        sentiment_panel_csv=SENTIMENT_MARKET_CSV,
        top_k=5,
        min_score=50.0,
        min_terms=2,
        max_df_ratio=0.3,
        breadth_power=0.5,
    ),
    "industry": FlowPreset(
        key="industry",
        label="行业政策",
        scope="行业政策",
        match_script="match_industry.py",
        match_label="关联同花顺全球行业板块 + 行业等权涨跌幅",
        matched_csv=_IND_MATCHED,
        keyword_output=_IND_KW,
        judged_csv=_IND_JUDGED,
        summary_csv=_IND_SUM,
        attach_script="attach_sentiment_to_industry.py",
        sentiment_panel_csv=SENTIMENT_INDUSTRY_CSV,
        top_k=3,
        min_score=2.0,
        min_terms=1,
        max_df_ratio=0.35,
        breadth_power=0.3,
    ),
    "macro": FlowPreset(
        key="macro",
        label="宏观海外",
        scope="宏观海外",
        match_script="match_macro.py",
        match_label="关联中证800 + 官方涨跌幅",
        matched_csv=_MACRO_MATCHED,
        keyword_output=_MACRO_KW,
        judged_csv=_MACRO_JUDGED,
        summary_csv=_MACRO_SUM,
        attach_script="attach_sentiment_to_macro.py",
        sentiment_panel_csv=SENTIMENT_MACRO_CSV,
        top_k=1,
        min_score=0.0,
        min_terms=0,
        max_df_ratio=0.35,
        breadth_power=0.3,
    ),
}


def get_flow(key: str) -> FlowPreset:
    if key not in FLOW_PRESETS:
        raise KeyError(f"未知 flow: {key!r}，可选: {', '.join(FLOW_PRESETS)}")
    return FLOW_PRESETS[key]
