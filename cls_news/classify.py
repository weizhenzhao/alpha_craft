#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对财联社新闻做规则分类（不依赖大模型），输出两层标签：
  - scope（作用范围）：个股 / 行业政策 / 宏观海外 / 市场行情 / 其他
  - event_type（事件类型）：ST退市 / 停复牌异动 / 业绩 / 减持增持 / 回购 / 股权控制权 /
                            中标合同 / 获批注册 / 互动平台 / 监管 / 政策 / 海外宏观 /
                            市场行情 / 基金ETF / 其他

设计要点：
  - 优先级匹配：从「最具体的个股事件」到「最宽泛的宏观」依次匹配，命中即停（first-match）。
    这样「某公司澄清美联储相关传闻」会先归到个股事件而不是宏观。
  - 用 title + content 一起匹配（标题往往太短）。
  - 个股类事件最适合做次日涨跌预测的输入；宏观/市场类通常无法归到单只股票。

示例：
  python3 cls_news/classify.py                       # 全量 raw → cls_news/data/cls_news_classified.csv
  python3 cls_news/classify.py --cls-file cls_news/data/raw/cls_telegraph_2026-05-22.csv
  python3 cls_classify_news.py --stock-only --out data/cls_news_stock_events.csv
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

_PKG = Path(__file__).resolve().parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.paths import ANALYSIS_TIME_BUCKETS, CLASSIFIED_CSV, PIPELINE_START_DATE, RAW_DIR  # noqa: E402
from cls_news.news_files import filter_cls_files_by_date, iter_cls_files  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_ROOT = _PKG

# ── 事件类型规则（按优先级从上到下，命中即停）──────────────────────────
# 每项：(event_type, scope, 正则)
RULES: List[Tuple[str, str, str]] = [
    ("ST退市", "个股", r"\*ST|(?<![A-Za-z])ST(?![A-Za-z])|退市|风险警示|终止上市|撤销.*警示"),
    ("停复牌异动", "个股", r"停牌|复牌|交易异常波动|股票异动|盘中临时停牌"),
    ("业绩", "个股", r"业绩|净利润|归母净利|营业收入|营收|预增|预减|预亏|扭亏|同比(增|降|减)|年报|半年报|季报|财报|分红|派息"),
    ("减持增持", "个股", r"减持|增持|拟转让.*股份|质押|解除质押"),
    ("回购", "个股", r"股份回购|回购股份|回购注销|回购方案|拟回购|回购计划|回购进展"),
    ("股权控制权", "个股", r"控制权|要约收购|协议转让|实际控制人|实控人|易主|资产重组|重大资产|资产注入|拟收购|拟购买"),
    ("中标合同", "个股", r"中标|中标候选|预中标|合同|订单|签约|签订|框架协议|采购"),
    ("获批注册", "个股", r"获批|注册证|药品注册|临床试验|一致性评价|获得.*批准|生产许可|医疗器械注册|认证"),
    ("互动平台", "个股", r"互动平台|投资者关系|投资者活动|回复.*投资者|在.*平台表示|调研纪要"),
    ("监管", "行业政策", r"证监会|上交所|深交所|北交所|交易所|问询函|关注函|立案(调查)?|处罚|监管(函|措施)|警示函"),
    ("政策", "行业政策", r"发改委|国务院|国常会|央行|人民银行|财政部|工信部|部委|印发|实施方案|发展规划|政策|补贴|约谈|意见稿|征求意见"),
    ("海外宏观", "宏观海外", r"美联储|联储|特朗普|拜登|美国|欧洲|欧元区|日本|英国|关税|原油|布伦特|WTI|黄金|加息|降息|非农|CPI|美股|纳指|道指|标普|地缘"),
    ("基金ETF", "市场行情", r"ETF|场内基金|净流入|净申购|份额(增|减|变动)|基金(经理|公告|份额)"),
    ("市场行情", "市场行情", r"涨停|跌停|连板|封板|涨超|跌超|大涨|大跌|板块|概念股|指数(涨|跌|报)|午评|收评|早盘|尾盘|资金(净|流)"),
]

_COMPILED = [(et, sc, re.compile(p)) for et, sc, p in RULES]

# 个股代码/简称括号模式，用于辅助判断「是否点名具体公司」
_CODE_RE = re.compile(r"(\d{6})\.(SH|SZ|BJ)|[\(（]\d{6}[\)）]")

# 海外/宏观强标志词：无 A股代码时命中即先归「宏观海外」，避免海外公司财报被误判为个股业绩
_FOREIGN_RE = re.compile(
    r"美联储|联储|美元|美股|纳指|道指|标普|特朗普|拜登|白宫|欧元|欧洲央行|英镑|日元|"
    r"LME|COMEX|布伦特|WTI|高盛|摩根|大摩|小摩|苹果公司|谷歌|微软|英伟达|特斯拉|耐克|"
    r"OpenAI|Meta|亚马逊|台积电|三星|联合国|以色列|以军|伊朗|伊拉克|乌克兰|俄罗斯|"
    r"墨西哥|巴西|加拿大|印度|越南|韩国|关税|加息|降息|非农|海外"
)


def time_bucket(publish_time: str) -> str:
    """按 A股交易时段给发布时间分段：盘前 / 盘中 / 尾盘 / 盘后。

    盘前 [00:00,09:30)；盘中 [09:30,14:30)（含午休）；尾盘 [14:30,15:00]；盘后 (15:00,24:00)。
    无法解析返回空字符串。
    """
    ts = pd.to_datetime(publish_time, errors="coerce")
    if pd.isna(ts):
        return ""
    mins = ts.hour * 60 + ts.minute
    if mins < 9 * 60 + 30:
        return "盘前"
    if mins < 14 * 60 + 30:
        return "盘中"
    if mins <= 15 * 60:
        return "尾盘"
    return "盘后"


def is_analysis_time_bucket(time_bucket: str) -> bool:
    """是否属于分析体系默认纳入的时段（尾盘、盘后、次日盘前）。"""
    return time_bucket in ANALYSIS_TIME_BUCKETS


def analysis_anchor_date(
    publish_date: pd.Timestamp,
    time_bucket: str,
    trading_dates: np.ndarray | None = None,
) -> pd.Timestamp:
    """情感/决策对齐日：尾盘/盘后 → 发布日；盘前 → 上一交易日（次日盘前归前一日窗口）。"""
    if pd.isna(publish_date) or not time_bucket:
        return pd.NaT
    pub = publish_date.normalize()
    if time_bucket == "盘前":
        if trading_dates is None or len(trading_dates) == 0:
            return pd.NaT
        pub64 = np.datetime64(pub.to_pydatetime().date(), "D")
        pos = int(np.searchsorted(trading_dates, pub64, side="left")) - 1
        if pos < 0:
            return pd.NaT
        return pd.Timestamp(trading_dates[pos])
    if time_bucket in ("尾盘", "盘后"):
        return pub
    return pd.NaT


def parse_time_buckets_arg(raw: str) -> frozenset[str] | None:
    """解析 match 的 --time-buckets：analysis=尾盘+盘后+盘前，all=不过滤。"""
    s = raw.strip().lower()
    if s in ("all", "*"):
        return None
    if s in ("analysis", "default", ""):
        return ANALYSIS_TIME_BUCKETS
    return frozenset(x.strip() for x in raw.split(",") if x.strip())


def classify_one(title: str, content: str) -> Tuple[str, str, bool]:
    """返回 (scope, event_type, has_stock_code)。"""
    text = f"{title}\n{content}"
    has_code = bool(_CODE_RE.search(text))
    # 无 A股代码且命中海外标志词 → 直接归宏观海外（防止「耐克营收」类误入个股业绩）
    if not has_code and _FOREIGN_RE.search(text):
        return "宏观海外", "海外宏观", False
    for event_type, scope, pat in _COMPILED:
        if pat.search(text):
            return scope, event_type, has_code
    # 未命中任何规则：若点名了具体个股代码，归「个股-其他公告」，否则「其他」
    if has_code:
        return "个股", "其他公告", True
    return "其他", "其他", False


def process(files: List[Path]) -> pd.DataFrame:
    rows: List[dict] = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
        except Exception as e:  # noqa: BLE001
            logger.warning("跳过 %s（读取失败：%s）", fp.name, e)
            continue
        if "id" not in df.columns:
            continue
        titles = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
        contents = df.get("content", pd.Series([""] * len(df))).fillna("").astype(str)
        for i in range(len(df)):
            scope, event_type, has_code = classify_one(titles.iloc[i], contents.iloc[i])
            r = df.iloc[i]
            pub_time = r.get("publish_time", "")
            rows.append({
                "id": r.get("id"),
                "publish_date": r.get("publish_date", ""),
                "publish_time": pub_time,
                "level": r.get("level", ""),
                "scope": scope,
                "event_type": event_type,
                "time_bucket": time_bucket(pub_time),
                "has_stock_code": int(has_code),
                "title": titles.iloc[i],
            })
        logger.info("%s：%d 条", fp.name, len(df))
    cols = ["id", "publish_date", "publish_time", "level", "scope",
            "event_type", "time_bucket", "has_stock_code", "title"]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    p = argparse.ArgumentParser(description="财联社新闻规则分类（scope + event_type）")
    p.add_argument("--cls-dir", default=str(RAW_DIR), help="新闻目录")
    p.add_argument("--cls-file", default=None, help="只处理单个文件")
    p.add_argument("--start-date", default=PIPELINE_START_DATE,
                   help=f"起始发布日期 YYYY-MM-DD（按文件名过滤，默认 {PIPELINE_START_DATE}）")
    p.add_argument("--end-date", default=None, help="结束发布日期 YYYY-MM-DD（按文件名过滤）")
    p.add_argument("--out", default=str(CLASSIFIED_CSV),
                   help="输出 CSV")
    p.add_argument("--stock-only", action="store_true",
                   help="只保留 scope=个股 的新闻（最适合做个股次日预测）")
    args = p.parse_args()

    if args.cls_file:
        files = [Path(args.cls_file)]
    else:
        files = sorted(Path(args.cls_dir).glob("cls_telegraph_*.csv"))
    files = filter_cls_files_by_date(files, args.start_date, args.end_date)
    if not files:
        raise SystemExit("未找到任何 cls CSV 文件")
    logger.info("待处理文件 %d 个", len(files))

    out_df = process(files)
    if args.stock_only:
        out_df = out_df[out_df["scope"] == "个股"].reset_index(drop=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    logger.info("完成：共 %d 条，写入 %s", len(out_df), out_path)
    # 打印分布
    logger.info("scope 分布：\n%s", out_df["scope"].value_counts().to_string())
    logger.info("event_type 分布：\n%s", out_df["event_type"].value_counts().to_string())
    logger.info("time_bucket 分布：\n%s", out_df["time_bucket"].value_counts().to_string())


if __name__ == "__main__":
    main()
