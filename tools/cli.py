"""CLI dispatcher for alpha_craft pipeline tools.

Usage:
    python -m tools.cli realtime-quotes [--date YYYY-MM-DD]
    python -m tools.cli jq-fundamentals [--last-days N | --start S --end E | --today]
    python -m tools.cli merge-panel [--last-days N] [--no-overwrite]
    python -m tools.cli alpha-incremental [--date YYYY-MM-DD] [--no-overwrite]
    python -m tools.cli cache-update [--dates latest|YYYY-MM-DD] [--no-overwrite]
    python -m tools.cli predict [--top 5] [--out data/predict/predict_linear.csv]
    python -m tools.cli postclose-jq-daily | postclose-index | postclose-fundamentals | postclose-panel
    python -m tools.cli postclose-sentiment [--last-days 5]
    python -m tools.cli regen-timing-report
    python -m tools.cli prepare-analysis [--date YYYY-MM-DD]
    python -m tools.cli workflow-realtime   [--date YYYY-MM-DD]
    python -m tools.cli workflow-postclose  [--start S --end E | --last-days N | --today]
    python -m tools.cli workflow-analyze    [--date YYYY-MM-DD]

Each subcommand prints a JSON result on stdout (logs go to logs/tools_YYYYMMDD.log).
Exit code is 0 only if the step/workflow succeeded — so crontab and shell can branch.
"""

from __future__ import annotations

import argparse
import json
import sys

from tools import steps as S


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _add_date_args(p, allow_today=True):
    p.add_argument("--date", dest="date", default=None, help="单日 YYYY-MM-DD")
    p.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD")
    p.add_argument("--last-days", type=int, default=None, help="回看最近 N 个交易日")
    if allow_today:
        p.add_argument("--today", action="store_true", help="用当天 start=end=today")


def _date_or_range(args, default_today=False):
    """Map --date to start=end=date; else pass start/end/last_days/today through."""
    if args.date:
        return dict(start=args.date, end=args.date)
    return dict(
        start=args.start, end=args.end, last_days=args.last_days,
        today=getattr(args, "today", False) or default_today,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tools.cli", description="alpha_craft pipeline tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("realtime-quotes", help="同花顺实时行情快照")
    sp.add_argument("--date", default=None)
    sp.add_argument("--refresh-token", default=None)

    for name in ("jq-fundamentals", "postclose-fundamentals"):
        sp = sub.add_parser(name, help="聚宽基本面 csv")
        _add_date_args(sp)

    sp = sub.add_parser("merge-panel", help="合并股票 panel（实时口径，默认 overwrite）")
    _add_date_args(sp)
    sp.add_argument("--no-overwrite", action="store_true")

    for name in ("postclose-jq-daily", "postclose-index", "postclose-panel"):
        sp = sub.add_parser(name, help=f"{name} 步骤")
        _add_date_args(sp)

    sp = sub.add_parser("postclose-sentiment", help="沪深300情绪指标（大盘择时）")
    _add_date_args(sp)

    sp = sub.add_parser("regen-timing-report", help="刷新大盘择时 echarts_report.html")

    sp = sub.add_parser("alpha-incremental", help="增量计算 alpha191 因子")
    sp.add_argument("--date", default=None, help="目标日期 YYYY-MM-DD (--target-date)")
    sp.add_argument("--no-overwrite", action="store_true")
    sp.add_argument("--workers", type=int, default=4)

    sp = sub.add_parser("cache-update", help="增量更新 factor_cache")
    sp.add_argument("--dates", default="latest")
    sp.add_argument("--no-overwrite", action="store_true")
    sp.add_argument("--workers", type=int, default=4)

    sp = sub.add_parser("predict", help="收益预测 → data/predict/predict_linear.csv")
    sp.add_argument("--top", type=int, default=5)
    sp.add_argument("--start-date", default="2025-01-01")
    sp.add_argument("--end-date", default="2026-12-31")
    sp.add_argument("--vol-lambda", type=float, default=0.0)
    sp.add_argument("--future-days", type=int, default=1)
    sp.add_argument("--out", default="data/predict/predict_linear.csv")

    sp = sub.add_parser("prepare-analysis", help="抽取末日预测 + OHLC + 因子 → JSON")
    sp.add_argument("--date", default=None)

    sp = sub.add_parser("workflow-realtime", help="工作流 A：盘中实时 6 步")
    sp.add_argument("--date", default=None)
    sp.add_argument("--refresh-token", default=None)

    sp = sub.add_parser("workflow-postclose", help="工作流 B：盘后聚宽覆盖 9 步（含大盘择时）")
    _add_date_args(sp)

    sp = sub.add_parser("workflow-analyze", help="工作流 C：准备分析数据")
    sp.add_argument("--date", default=None)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    no_ov = getattr(args, "no_overwrite", False)

    if args.cmd == "realtime-quotes":
        r = S.realtime_quotes(date=args.date, refresh_token=args.refresh_token)
        _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd in ("jq-fundamentals", "postclose-fundamentals"):
        kw = _date_or_range(args)
        fn = S.jq_fundamentals if args.cmd == "jq-fundamentals" else S.postclose_fundamentals
        r = fn(**kw); _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "merge-panel":
        kw = _date_or_range(args)
        r = S.merge_panel(overwrite=not no_ov, **kw)
        _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "postclose-jq-daily":
        r = S.postclose_jq_daily(**_date_or_range(args)); _print(r.as_dict()); return 0 if r.ok else 1
    if args.cmd == "postclose-index":
        r = S.postclose_index(**_date_or_range(args)); _print(r.as_dict()); return 0 if r.ok else 1
    if args.cmd == "postclose-panel":
        r = S.postclose_panel(**_date_or_range(args)); _print(r.as_dict()); return 0 if r.ok else 1
    if args.cmd == "postclose-sentiment":
        r = S.postclose_sentiment(**_date_or_range(args)); _print(r.as_dict()); return 0 if r.ok else 1
    if args.cmd == "regen-timing-report":
        r = S.regen_timing_report(); _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "alpha-incremental":
        r = S.alpha_incremental(target_date=args.date, overwrite=not no_ov, workers=args.workers)
        _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "cache-update":
        r = S.cache_update(dates=args.dates, overwrite=not no_ov, workers=args.workers)
        _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "predict":
        r = S.predict(top=args.top, start_date=args.start_date, end_date=args.end_date,
                       vol_lambda=args.vol_lambda, future_days=args.future_days, out=args.out)
        _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "prepare-analysis":
        r = S.prepare_analysis(date=args.date)
        _print(r.as_dict()); return 0 if r.ok else 1

    if args.cmd == "workflow-realtime":
        r = S.workflow_realtime(date=args.date, refresh_token=args.refresh_token)
        _print(r); return 0 if r["ok"] else 1

    if args.cmd == "workflow-postclose":
        if args.date:
            kw = dict(start=args.date, end=args.date)
        else:
            kw = dict(start=args.start, end=args.end, last_days=args.last_days)
        r = S.workflow_postclose(**kw)
        _print(r); return 0 if r["ok"] else 1

    if args.cmd == "workflow-analyze":
        r = S.workflow_analyze(date=args.date)
        _print(r); return 0 if r["ok"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
