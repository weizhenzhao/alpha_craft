#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""财联社新闻分析端到端流水线。

支持四条入口（--flow）：
  stock    个股
  industry 行业政策
  macro    宏观海外
  all      三条依次执行 + 合并产出（见 merge_outputs.py）

示例：
  python3 cls_news/pipeline.py                         # 个股
  python3 cls_news_pipeline_all.py                     # 三合一
  python3 cls_news/pipeline.py --flow all --from-step match
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_PROJECT = _PKG.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from cls_news.flows import FLOW_PRESETS, FlowPreset, get_flow  # noqa: E402
from cls_news.merge_outputs import merge_all  # noqa: E402
from cls_news.paths import (  # noqa: E402
    CLASSIFIED_CSV,
    JUDGED_ALL_CSV,
    JUDGED_CSV,
    KEYWORD_ALL_BY_RETURN_CSV,
    KEYWORD_ALL_CSV,
    KEYWORD_OUTPUT,
    MARKET_CSV,
    MATCHED_ALL_CSV,
    MACRO_INDEX_XLSX,
    MATCHED_CSV,
    PIPELINE_START_DATE,
    RAW_DIR,
    SENTIMENT_ALL_CSV,
    SENTIMENT_INDUSTRY_CSV,
    SENTIMENT_MACRO_CSV,
    SENTIMENT_MARKET_CSV,
    STOCK_MB_CSV,
    SUMMARY_ALL_CSV,
    SUMMARY_CSV,
    UNIVERSE_CSV,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_PY = sys.executable

STEP_ORDER = ("fetch", "classify", "match", "keywords", "judge", "stats", "attach", "merge")

SHARED_STEPS = frozenset({"fetch", "classify"})
PER_FLOW_STEPS = frozenset({"match", "keywords", "judge", "stats", "attach"})
FLOW_KEYS = tuple(FLOW_PRESETS)


def _run(cmd: list[str], *, dry_run: bool) -> None:
    line = " ".join(cmd)
    logger.info(">>> %s", line)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(_PROJECT), check=True)


def step_fetch(args: argparse.Namespace) -> None:
    cmd = [
        _PY, str(_PKG / "crawler.py"),
        "--mode", "fetch",
        "--dir", str(args.cls_dir),
    ]
    if args.start_date:
        cmd += ["--start", args.start_date]
    if args.end_date:
        cmd += ["--end", args.end_date]
    _run(cmd, dry_run=args.dry_run)


def step_classify(args: argparse.Namespace) -> None:
    cmd = [
        _PY, str(_PKG / "classify.py"),
        "--cls-dir", str(args.cls_dir),
        "--out", str(args.classified_csv),
    ]
    if args.cls_file:
        cmd += ["--cls-file", str(args.cls_file)]
    if args.start_date:
        cmd += ["--start-date", args.start_date]
    if args.end_date:
        cmd += ["--end-date", args.end_date]
    _run(cmd, dry_run=args.dry_run)


def step_match(args: argparse.Namespace) -> None:
    preset = get_flow(args.flow)
    script = _PKG / preset.match_script
    cmd = [
        _PY, str(script),
        "--cls-dir", str(args.cls_dir),
        "--out", str(args.matched_csv),
        "--classified-csv", str(args.classified_csv),
        "--scope", args.scope,
    ]
    if preset.key == "stock":
        cmd += [
            "--mb-csv", str(args.mb_csv),
            "--top-k", str(args.top_k),
            "--min-score", str(args.min_score),
            "--min-terms", str(args.min_terms),
            "--max-df-ratio", str(args.max_df_ratio),
            "--breadth-power", str(args.breadth_power),
            "--universe-csv", str(args.universe_csv),
        ]
        if args.no_industry:
            cmd += ["--no-industry"]
        if args.no_universe_filter:
            cmd += ["--no-universe-filter"]
        if args.no_breadth_penalty:
            cmd += ["--no-breadth-penalty"]
    elif preset.key == "industry":
        cmd += [
            "--mb-csv", str(args.mb_csv),
            "--universe-csv", str(args.universe_csv),
            "--top-k", str(args.top_k),
            "--min-score", str(args.min_score),
            "--min-terms", str(args.min_terms),
        ]
    else:
        cmd += ["--index-xlsx", str(args.macro_index_xlsx)]
    if args.cls_file:
        cmd += ["--cls-file", str(args.cls_file)]
    if args.start_date:
        cmd += ["--start-date", args.start_date]
    if args.end_date:
        cmd += ["--end-date", args.end_date]
    if args.all_time_buckets:
        cmd += ["--all-time-buckets"]
    elif args.time_buckets != "analysis":
        cmd += ["--time-buckets", args.time_buckets]
    _run(cmd, dry_run=args.dry_run)


def step_keywords(args: argparse.Namespace) -> None:
    cmd = [
        _PY, str(_PKG / "sentiment" / "impact_next_day_return.py"),
        "--input-csv", str(args.matched_csv),
        "--analyze-keywords",
        "--keyword-output", str(args.keyword_output),
        "--keyword-vocab-top", str(args.keyword_vocab_top),
        "--keyword-samples", str(args.keyword_samples),
        "--keyword-min-count", str(args.keyword_min_count),
    ]
    if args.keyword_max_rows is not None:
        cmd += ["--keyword-max-rows", str(args.keyword_max_rows)]
    _run(cmd, dry_run=args.dry_run)


def step_judge(args: argparse.Namespace) -> None:
    cmd = [
        _PY, str(_PKG / "sentiment" / "judge.py"),
        "--input-csv", str(args.matched_csv),
        "--output", str(args.judged_csv),
        "--flow", args.flow,
    ]
    _run(cmd, dry_run=args.dry_run)


def step_stats(args: argparse.Namespace) -> None:
    cmd = [
        _PY, str(_PKG / "sentiment" / "next_day_stats.py"),
        "--input-csv", str(args.matched_csv),
        "--output-summary", str(args.summary_csv),
        "--flow", args.flow,
    ]
    if args.market_csv:
        cmd += ["--market", str(args.market_csv)]
    _run(cmd, dry_run=args.dry_run)


def step_attach(args: argparse.Namespace) -> None:
    preset = get_flow(args.flow)
    if not preset.attach_script:
        logger.info("flow=%s 无 attach 步骤，跳过", args.flow)
        return
    cmd = [_PY, str(_PKG / preset.attach_script)]
    if preset.key == "stock":
        cmd += [
            "--judged-csv", str(args.judged_csv),
            "--universe-csv", str(args.universe_csv),
            "--output", str(args.sentiment_panel_csv),
        ]
    elif preset.key == "industry":
        cmd += [
            "--judged-csv", str(args.judged_csv),
            "--universe-csv", str(args.universe_csv),
            "--mb-csv", str(args.mb_csv),
            "--output", str(args.sentiment_panel_csv),
        ]
    else:
        cmd += [
            "--judged-csv", str(args.judged_csv),
            "--index-xlsx", str(args.macro_index_xlsx),
            "--output", str(args.sentiment_panel_csv),
        ]
    if args.date_key:
        cmd += ["--date-key", args.date_key]
    if args.news_only:
        cmd += ["--news-only"]
    _run(cmd, dry_run=args.dry_run)


def step_merge(args: argparse.Namespace) -> None:
    if args.dry_run:
        logger.info(">>> merge_all()")
        return
    merge_all()


def args_for_flow(base: argparse.Namespace, flow_key: str) -> argparse.Namespace:
    """复制参数并套用指定 flow 的 preset 路径与 match 默认值。"""
    preset = get_flow(flow_key)
    ns = argparse.Namespace(**vars(base))
    ns.flow = flow_key
    ns.scope = preset.scope
    ns.matched_csv = preset.matched_csv
    ns.keyword_output = preset.keyword_output
    ns.judged_csv = preset.judged_csv
    ns.summary_csv = preset.summary_csv
    ns.sentiment_panel_csv = preset.sentiment_panel_csv
    ns.top_k = preset.top_k
    ns.min_score = preset.min_score
    ns.min_terms = preset.min_terms
    ns.max_df_ratio = preset.max_df_ratio
    ns.breadth_power = preset.breadth_power
    ns.no_industry = preset.no_industry
    return ns


STEP_FUNCS = {
    "fetch": step_fetch,
    "classify": step_classify,
    "match": step_match,
    "keywords": step_keywords,
    "judge": step_judge,
    "stats": step_stats,
    "attach": step_attach,
    "merge": step_merge,
}

STEP_LABELS = {
    "fetch": "抓取 cls 原始新闻",
    "classify": "新闻分类 (scope/event_type/time_bucket)",
    "match": "关联目标实体 + 涨跌幅",  # 具体说明见 flow.match_label
    "keywords": "jieba TF-IDF 关键词 vs 涨跌幅",
    "judge": "规则情感标注",
    "stats": "情感分组汇总统计",
    "attach": "情感特征关联日度面板",
    "merge": "合并三 flow 产出",
}


def parse_steps(
    raw: str | None,
    *,
    from_step: str | None,
    to_step: str | None,
    include_merge: bool = False,
) -> list[str]:
    if raw:
        steps = [s.strip() for s in raw.split(",") if s.strip()]
    else:
        steps = [s for s in STEP_ORDER if s != "fetch"]
        if not include_merge:
            steps = [s for s in steps if s != "merge"]

    unknown = set(steps) - set(STEP_ORDER)
    if unknown:
        raise SystemExit(f"未知步骤: {sorted(unknown)}，可选: {', '.join(STEP_ORDER)}")

    if from_step:
        if from_step not in STEP_ORDER:
            raise SystemExit(f"未知 --from-step: {from_step}")
        steps = [s for s in steps if STEP_ORDER.index(s) >= STEP_ORDER.index(from_step)]
    if to_step:
        if to_step not in STEP_ORDER:
            raise SystemExit(f"未知 --to-step: {to_step}")
        steps = [s for s in steps if STEP_ORDER.index(s) <= STEP_ORDER.index(to_step)]
    return steps


def build_parser(*, flow_key: str = "stock") -> argparse.ArgumentParser:
    preset = get_flow(flow_key if flow_key != "all" else "stock")
    flow_help = "stock=个股, industry=行业政策, macro=宏观海外, all=三合一"
    p = argparse.ArgumentParser(
        description=(
            "财联社新闻分析端到端流水线"
            + (f" [{preset.label}]" if flow_key != "all" else " [三合一]")
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "步骤顺序: " + " → ".join(f"{i}.{name}" for i, name in enumerate(STEP_ORDER))
            + f"\n\n当前 flow={flow_key}。"
            + (f"\n单 flow 可选: {', '.join(FLOW_KEYS)}" if flow_key != "all" else "")
            + "\nall 模式：classify 跑一次，match~attach 按 stock→industry→macro 各跑一遍，最后 merge。"
        ),
    )

    p.add_argument(
        "--flow",
        choices=(*FLOW_KEYS, "all"),
        default=flow_key,
        help=flow_help,
    )

    p.add_argument("--steps", default=None,
                   help=f"逗号分隔要跑的步骤（默认除 fetch 外全部）。可选: {','.join(STEP_ORDER)}")
    p.add_argument("--from-step", choices=STEP_ORDER, default=None, help="从该步骤起执行")
    p.add_argument("--to-step", choices=STEP_ORDER, default=None, help="执行到该步骤止")
    p.add_argument("--fetch", action="store_true", help="包含第 0 步：抓取 cls 新闻")
    p.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")

    p.add_argument("--cls-dir", type=Path, default=RAW_DIR, help="原始 cls 新闻目录")
    p.add_argument("--cls-file", type=Path, default=None, help="只处理单个 cls CSV")
    p.add_argument("--mb-csv", type=Path, default=STOCK_MB_CSV)
    p.add_argument("--universe-csv", type=Path, default=UNIVERSE_CSV)
    p.add_argument("--macro-index-xlsx", type=Path, default=MACRO_INDEX_XLSX)
    p.add_argument("--market-csv", type=Path, default=MARKET_CSV)

    p.add_argument("--scope", default=preset.scope,
                   help="match 步骤保留的 scope，逗号分隔（如 个股,行业政策；all=全部）")
    p.add_argument("--start-date", default=PIPELINE_START_DATE,
                   help=f"起始发布日期 YYYY-MM-DD（默认 {PIPELINE_START_DATE}）")
    p.add_argument("--end-date", default=None, help="结束发布日期 YYYY-MM-DD")
    p.add_argument(
        "--time-buckets",
        default="analysis",
        help="match 保留的发布时段：analysis=尾盘+盘后+次日盘前（默认），all=全部",
    )
    p.add_argument(
        "--all-time-buckets",
        action="store_true",
        help="match 纳入全部时段（盘前/盘中/尾盘/盘后）",
    )
    p.add_argument("--top-k", type=int, default=preset.top_k)
    p.add_argument("--min-score", type=float, default=preset.min_score, help="match 得分阈值")
    p.add_argument("--min-terms", type=int, default=preset.min_terms, help="match 最少命中词数")
    p.add_argument("--max-df-ratio", type=float, default=preset.max_df_ratio)
    p.add_argument("--breadth-power", type=float, default=preset.breadth_power)
    p.add_argument("--no-industry", action="store_true", default=preset.no_industry)
    p.add_argument("--no-universe-filter", action="store_true")
    p.add_argument("--no-breadth-penalty", action="store_true")

    p.add_argument("--keyword-vocab-top", type=int, default=50_000)
    p.add_argument("--keyword-samples", type=int, default=100)
    p.add_argument("--keyword-min-count", type=int, default=100)
    p.add_argument("--keyword-max-rows", type=int, default=None)

    p.add_argument("--classified-csv", type=Path, default=CLASSIFIED_CSV)
    p.add_argument("--matched-csv", type=Path, default=preset.matched_csv)
    p.add_argument("--keyword-output", type=Path, default=preset.keyword_output)
    p.add_argument("--judged-csv", type=Path, default=preset.judged_csv)
    p.add_argument("--summary-csv", type=Path, default=preset.summary_csv)
    p.add_argument("--sentiment-panel-csv", type=Path, default=preset.sentiment_panel_csv)
    p.add_argument(
        "--date-key",
        choices=("publish_date", "next_trade_date", "analysis_anchor_date"),
        default="analysis_anchor_date",
        help="attach 按哪一列日期聚合情感（默认 analysis_anchor_date=尾盘/盘后/次日盘前决策窗口）",
    )
    p.add_argument("--news-only", action="store_true", help="attach 只保留有新闻情感特征的行")
    return p


def _parse_flow_from_argv(argv: list[str] | None) -> str:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--flow", choices=(*FLOW_KEYS, "all"), default="stock")
    ns, _ = pre.parse_known_args(argv)
    return ns.flow


def _log_outputs(args: argparse.Namespace, steps: list[str], preset: FlowPreset | None) -> None:
    outputs: list[str] = []
    if "classify" in steps:
        outputs.append(f"分类: {args.classified_csv}")
    if args.flow == "all":
        if "match" in steps:
            outputs.append(f"新闻×实体(分 flow): cls_news/data/cls_news_*.csv")
        if "keywords" in steps:
            outputs.append(f"关键词(分 flow): cls_news/data/cls_keyword_analysis_*.csv")
        if "judge" in steps:
            outputs.append(f"情感标注(分 flow): cls_news/data/cls_keyword_sentiment_judged*.csv")
        if "stats" in steps:
            outputs.append(f"汇总(分 flow): cls_news/data/cls_keyword_sentiment_next_day_summary*.csv")
        if "attach" in steps:
            outputs.append("情感面板(分 flow): market/industry/macro_with_keyword_sentiment.csv")
        if "merge" in steps:
            outputs.extend([
                f"合并 matched: {MATCHED_ALL_CSV}",
                f"合并 judged: {JUDGED_ALL_CSV}",
                f"合并 summary: {SUMMARY_ALL_CSV}",
                f"合并 keywords: {KEYWORD_ALL_CSV}",
                f"合并 keywords(by_return): {KEYWORD_ALL_BY_RETURN_CSV}",
                f"合并 sentiment panel(个股+行业/宏观列): {SENTIMENT_ALL_CSV}",
            ])
    else:
        if preset is None:
            preset = get_flow(args.flow)
        if "match" in steps:
            entity = {"stock": "新闻×个股", "industry": "新闻×行业", "macro": "新闻×大盘指数"}[args.flow]
            outputs.append(f"{entity}: {args.matched_csv}")
        if "keywords" in steps:
            base = args.keyword_output
            outputs.append(f"关键词: {base}")
            outputs.append(f"关键词(按收益): {base.with_name(base.stem + '_by_return' + base.suffix)}")
            outputs.append(f"关键词(样本): {base.with_name(base.stem + '_samples' + base.suffix)}")
        if "judge" in steps:
            outputs.append(f"情感标注: {args.judged_csv}")
        if "stats" in steps:
            outputs.append(f"汇总统计: {args.summary_csv}")
        if "attach" in steps and preset.attach_script:
            outputs.append(f"情感面板: {args.sentiment_panel_csv}")
    for line in outputs:
        logger.info("  %s", line)


def main(argv: list[str] | None = None) -> None:
    flow_key = _parse_flow_from_argv(argv)
    args = build_parser(flow_key=flow_key).parse_args(argv)
    is_all = args.flow == "all"
    preset = get_flow(args.flow) if not is_all else None

    steps = parse_steps(
        args.steps,
        from_step=args.from_step,
        to_step=args.to_step,
        include_merge=is_all,
    )
    if args.fetch and "fetch" not in steps:
        steps = ["fetch"] + steps

    if is_all:
        logger.info("流水线 [all / 三合一] 步骤: %s", " → ".join(steps))
    else:
        logger.info("流水线 [%s / %s] 步骤: %s", args.flow, preset.label, " → ".join(steps))
    logger.info("原始新闻目录: %s", args.cls_dir)
    logger.info("产出目录: %s", CLASSIFIED_CSV.parent)
    if not args.all_time_buckets and args.time_buckets == "analysis":
        logger.info("分析时段：尾盘 + 盘后 + 次日盘前（盘前归上一交易日；可用 --all-time-buckets 恢复全时段）")

    for name in steps:
        label = STEP_LABELS[name]
        if name in PER_FLOW_STEPS and is_all:
            logger.info("========== [%s] %s（stock → industry → macro）==========", name, label)
            for fk in FLOW_KEYS:
                flow_args = args_for_flow(args, fk)
                fpreset = get_flow(fk)
                flabel = label if name != "match" else fpreset.match_label
                logger.info("--- flow=%s / %s: %s ---", fk, fpreset.label, flabel)
                STEP_FUNCS[name](flow_args)
        else:
            if name == "match" and not is_all:
                label = preset.match_label
            logger.info("========== [%s] %s ==========", name, label)
            STEP_FUNCS[name](args)

    logger.info("========== 流水线完成 ==========")
    _log_outputs(args, steps, preset)


if __name__ == "__main__":
    main()
