"""合并产出 CSV 英文字段 → 中文列名。"""

from __future__ import annotations

import pandas as pd

COLUMN_CN: dict[str, str] = {
    "flow": "流水线",
    "news_id": "新闻ID",
    "publish_date": "发布日期",
    "publish_time": "发布时间",
    "scope": "范围",
    "event_type": "事件类型",
    "time_bucket": "时段",
    "analysis_anchor_date": "决策对齐日",
    "title": "标题",
    "content": "正文",
    "code": "代码",
    "next_trade_date": "下一交易日",
    "next_day_pct": "次日涨跌幅(%)",
    "score": "匹配得分",
    "n_terms": "命中词数",
    "stock_term_count": "股票词数",
    "match_terms": "命中词",
    "match_fields": "命中字段",
    "keyword_positive_hits": "正向词命中",
    "keyword_negative_hits": "负向词命中",
    "keyword_sentiment": "关键词情感",
    "trade_date": "交易日",
    "kw_news_count": "新闻条数",
    "kw_sent_pos": "情感正向条数",
    "kw_sent_neg": "情感负向条数",
    "kw_sent_neu": "情感中性条数",
    "kw_sentiment_score": "情感得分",
    "kw_sentiment_dom": "主导情感",
    "kw_sentiment_last": "末条新闻情感",
    "kw_has_news": "是否有新闻",
    "ind_涨跌幅(%)": "行业涨跌幅(%)",
    "ind_kw_news_count": "行业新闻条数",
    "ind_kw_sent_pos": "行业情感正向条数",
    "ind_kw_sent_neg": "行业情感负向条数",
    "ind_kw_sent_neu": "行业情感中性条数",
    "ind_kw_sentiment_score": "行业情感得分",
    "ind_kw_sentiment_dom": "行业主导情感",
    "ind_kw_sentiment_last": "行业末条新闻情感",
    "ind_kw_has_news": "行业是否有新闻",
    "ind_next_day_pct": "行业次日涨跌幅(%)",
    "macro_涨跌幅(%)": "宏观涨跌幅(%)",
    "macro_kw_news_count": "宏观新闻条数",
    "macro_kw_sent_pos": "宏观情感正向条数",
    "macro_kw_sent_neg": "宏观情感负向条数",
    "macro_kw_sent_neu": "宏观情感中性条数",
    "macro_kw_sentiment_score": "宏观情感得分",
    "macro_kw_sentiment_dom": "宏观主导情感",
    "macro_kw_sentiment_last": "宏观末条新闻情感",
    "macro_kw_has_news": "宏观是否有新闻",
    "macro_next_day_pct": "宏观次日涨跌幅(%)",
    "keyword": "关键词",
    "avg_return": "平均涨跌幅(%)",
    "total_return": "累计涨跌幅(%)",
    "std_return": "涨跌幅标准差(%)",
    "min_return": "最小涨跌幅(%)",
    "max_return": "最大涨跌幅(%)",
    "up_count": "上涨次数",
    "down_count": "下跌次数",
    "mean": "平均涨跌幅(%)",
    "median": "涨跌幅中位数(%)",
    "std": "涨跌幅标准差(%)",
}

FLOW_VALUE_CN = {"stock": "个股", "industry": "行业政策", "macro": "宏观海外"}


def to_chinese_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "flow" in out.columns:
        out["flow"] = out["flow"].astype(str).replace(FLOW_VALUE_CN)
    rename = {c: COLUMN_CN[c] for c in out.columns if c in COLUMN_CN}
    if "count" in out.columns and "count" not in rename:
        if "keyword" in out.columns:
            rename["count"] = "出现次数"
        else:
            rename["count"] = "样本数"
    return out.rename(columns=rename)


def write_csv_cn(df: pd.DataFrame, path) -> None:
    to_chinese_columns(df).to_csv(path, index=False, encoding="utf-8-sig")
