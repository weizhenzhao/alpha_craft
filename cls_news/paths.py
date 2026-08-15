"""cls_news 模块统一路径（脚本输出与原始新闻均在此目录下 data/）。"""

from __future__ import annotations

from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_ROOT.parent

# 流水线默认起始发布日期（fetch / classify / match 等步骤共用）
PIPELINE_START_DATE = "2020-01-01"

# 分析体系默认纳入的发布时段（classify.time_bucket）
# 盘前在 attach 时按 analysis_anchor_date 归到上一交易日（次日盘前 → 前一日决策窗口）
ANALYSIS_TIME_BUCKETS = frozenset({"尾盘", "盘后", "盘前"})

# 流水线产出与原始 cls 新闻
DATA_DIR = PKG_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

# 项目级参考数据（只读，不迁移）
STOCK_MB_CSV = PROJECT_ROOT / "data" / "stock_main_business.csv"
UNIVERSE_CSV = PROJECT_ROOT / "data" / "csi800_jq_stock_daily.csv"
IFIND_UNIVERSE_CSV = PROJECT_ROOT / "data" / "getMktEqud_iFinD_all.csv"
MARKET_CSV = PROJECT_ROOT / "data" / "iFinD_stock_tol.csv"
MACRO_INDEX_CSV = PROJECT_ROOT / "data" / "csi800_jq_index_daily.csv"
MACRO_INDEX_XLSX = MACRO_INDEX_CSV  # 兼容旧参数名 --index-xlsx

# 默认输出文件
CLASSIFIED_CSV = DATA_DIR / "cls_news_classified.csv"
MATCHED_CSV = DATA_DIR / "cls_news_main_business.csv"
KEYWORD_OUTPUT = DATA_DIR / "cls_keyword_analysis_main_business.csv"
JUDGED_CSV = DATA_DIR / "cls_keyword_sentiment_judged.csv"
SUMMARY_CSV = DATA_DIR / "cls_keyword_sentiment_next_day_summary.csv"
SENTIMENT_MARKET_CSV = DATA_DIR / "market_with_keyword_sentiment.csv"

# 行业政策 / 宏观海外 流水线产出（个股仍用上方默认名，保持兼容）
MATCHED_INDUSTRY_CSV = DATA_DIR / "cls_news_industry.csv"
KEYWORD_INDUSTRY_OUTPUT = DATA_DIR / "cls_keyword_analysis_industry.csv"
JUDGED_INDUSTRY_CSV = DATA_DIR / "cls_keyword_sentiment_judged_industry.csv"
SUMMARY_INDUSTRY_CSV = DATA_DIR / "cls_keyword_sentiment_next_day_summary_industry.csv"
SENTIMENT_INDUSTRY_CSV = DATA_DIR / "industry_with_keyword_sentiment.csv"

MATCHED_MACRO_CSV = DATA_DIR / "cls_news_macro.csv"
KEYWORD_MACRO_OUTPUT = DATA_DIR / "cls_keyword_analysis_macro.csv"
JUDGED_MACRO_CSV = DATA_DIR / "cls_keyword_sentiment_judged_macro.csv"
SUMMARY_MACRO_CSV = DATA_DIR / "cls_keyword_sentiment_next_day_summary_macro.csv"
SENTIMENT_MACRO_CSV = DATA_DIR / "macro_with_keyword_sentiment.csv"

# 三 flow 合并产出
MATCHED_ALL_CSV = DATA_DIR / "cls_news_matched_all.csv"
JUDGED_ALL_CSV = DATA_DIR / "cls_keyword_sentiment_judged_all.csv"
SUMMARY_ALL_CSV = DATA_DIR / "cls_keyword_sentiment_next_day_summary_all.csv"
KEYWORD_ALL_CSV = DATA_DIR / "cls_keyword_analysis_all.csv"
KEYWORD_ALL_BY_RETURN_CSV = DATA_DIR / "cls_keyword_analysis_all_by_return.csv"
SENTIMENT_ALL_CSV = DATA_DIR / "sentiment_panel_all.csv"
