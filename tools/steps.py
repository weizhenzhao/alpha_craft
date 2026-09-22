"""Pipeline step functions for alpha_craft.

Each step is a thin, idempotent wrapper around an existing script. Steps are the
single source of truth — both `cli.py` (for crontab) and `mcp_server.py` (for
agents) call these, so the two surfaces never drift.

Design:
- Every step returns a dict {ok, exit_code, step, cmd, cwd, log, duration_sec, tail}.
- On failure (non-zero exit), ok=False but we never raise — callers (workflows)
  decide whether to abort or continue. This makes single-step retries trivial,
  which is exactly what was needed to fix the "2026-07-10 alphas all zero" case.
- `target_date` / `dates` params let you re-run a single calendar day without
  re-running the whole chain.
- Logs append to logs/tools_YYYYMMDD.log with a clear [step] header.
"""

from __future__ import annotations

import datetime as _dt
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = os.environ.get("ALPHA_CRAFT_PYTHON", "/root/miniconda3/bin/python3")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# 125 alpha191 + alpha001 + alpha205。日更实际以缓存列为准（--alpha-from-cache）。
# Centralized here so every caller agrees.
ALPHA_LIST = (
    "alpha192,alpha114,alpha140,alpha046,alpha163,alpha171,alpha184,alpha041,alpha048,"
    "alpha026,alpha121,alpha168,alpha196,alpha111,alpha012,alpha008,alpha099,alpha025,"
    "alpha042,alpha166,alpha142,alpha120,alpha037,alpha001,alpha054,alpha061,alpha185,alpha098,"
    "alpha002,alpha156,alpha004,alpha062,alpha006,alpha183,alpha035,alpha072,alpha038,"
    "alpha108,alpha086,alpha039,alpha033,alpha007,alpha170,alpha165,alpha005,alpha032,"
    "alpha164,alpha016,alpha091,alpha015,alpha064,alpha144,alpha087,alpha136,alpha113,"
    "alpha182,alpha154,alpha103,alpha125,alpha157,alpha105,alpha056,alpha073,alpha104,"
    "alpha130,alpha191,alpha123,alpha092,alpha181,alpha148,alpha141,alpha085,alpha077,"
    "alpha127,alpha115,alpha013,alpha076,alpha129,alpha186,alpha119,alpha101,alpha107,"
    "alpha180,alpha068,alpha169,alpha028,alpha151,alpha152,alpha179,alpha060,alpha146,"
    "alpha044,alpha074,alpha084,alpha155,alpha058,alpha094,alpha135,alpha131,alpha075,"
    "alpha132,alpha036,alpha177,alpha134,alpha116,alpha122,alpha010,alpha145,alpha176,"
    "alpha188,alpha069,alpha011,alpha021,alpha162,alpha043,alpha045,alpha200,alpha178,"
    "alpha022,alpha109,alpha198,alpha117,alpha159,alpha158,alpha124,alpha205"
)


def _jq_env() -> dict:
    """Inherit current env + JQ credentials（读 jq_credentials.local.env，环境变量优先）。"""
    try:
        dd = os.path.join(BASE_DIR, "data_daily")
        if dd not in sys.path:
            sys.path.insert(0, dd)
        from jq_common import load_jq_credentials  # noqa: E402
        load_jq_credentials()
    except Exception:
        pass
    env = os.environ.copy()
    env["JQ_USER"] = env.get("JQ_USER", "")
    env["JQ_PASSWORD"] = env.get("JQ_PASSWORD", "")
    env["PATH"] = "/root/miniconda3/bin:" + env.get("PATH", "")
    env["INDUSTRY_SOURCE"] = env.get("INDUSTRY_SOURCE", "sw")
    return env


def _base_env() -> dict:
    env = os.environ.copy()
    env["PATH"] = "/root/miniconda3/bin:" + env.get("PATH", "")
    env["INDUSTRY_SOURCE"] = env.get("INDUSTRY_SOURCE", "sw")
    return env


# ---------------------------------------------------------------------------
# Result type & runner
# ---------------------------------------------------------------------------


@dataclass
class StepResult:
    ok: bool
    step: str
    exit_code: int
    cmd: list
    cwd: str
    log: str
    duration_sec: float
    tail: str = ""
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {
            "ok": self.ok,
            "step": self.step,
            "exit_code": self.exit_code,
            "cmd": self.cmd,
            "cwd": self.cwd,
            "log": self.log,
            "duration_sec": round(self.duration_sec, 2),
            "tail": self.tail[-2000:],
        }
        d.update(self.extra)
        return d


def _today() -> str:
    return _dt.date.today().strftime("%Y-%m-%d")


def _date_args(
    last_days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    today: bool = False,
) -> list:
    """Build date CLI args shared by jqdata_daily / jq_index_daily / jq_stock_* scripts.

    Precedence: start/end > last_days > today > default(--last-days 1).
    """
    if start or end:
        s = start or end
        e = end or start
        return ["--start", s, "--end", e]
    if last_days is not None:
        return ["--last-days", str(last_days)]
    if today:
        t = _today()
        return ["--start", t, "--end", t]
    return ["--last-days", "1"]


def _log_path() -> str:
    os.makedirs(LOGS_DIR, exist_ok=True)
    return os.path.join(LOGS_DIR, f"tools_{_today()}.log")


def _run(step: str, cmd: list, cwd: str, env: dict | None = None, timeout: int = 3600) -> StepResult:
    """Run a subprocess, stream to log + capture tail. Never raises."""
    log = _log_path()
    header = f"\n[{_dt.datetime.now().strftime('%H:%M:%S')}] >>> {step}: {' '.join(cmd)} (cwd={cwd})\n"
    with open(log, "a", encoding="utf-8") as f:
        f.write(header)
    t0 = _dt.datetime.now()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env or _base_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        with open(log, "a", encoding="utf-8") as f:
            f.write(out)
            if proc.returncode != 0:
                f.write(f"\n[EXIT {proc.returncode}] {step} FAILED\n")
            else:
                f.write(f"\n[EXIT 0] {step} ok\n")
        return StepResult(
            ok=proc.returncode == 0,
            step=step,
            exit_code=proc.returncode,
            cmd=cmd,
            cwd=cwd,
            log=log,
            duration_sec=(_dt.datetime.now() - t0).total_seconds(),
            tail=out[-2000:],
        )
    except subprocess.TimeoutExpired as e:
        msg = f"[TIMEOUT after {timeout}s] {step}\n{e}"
        with open(log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        return StepResult(False, step, 124, cmd, cwd, log, (_dt.datetime.now() - t0).total_seconds(), msg)
    except Exception as e:  # pragma: no cover - defensive
        msg = f"[EXC] {step}: {e}"
        with open(log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        return StepResult(False, step, 1, cmd, cwd, log, (_dt.datetime.now() - t0).total_seconds(), msg)


# ---------------------------------------------------------------------------
# Realtime workflow steps (同花顺实时 + 聚宽基本面 + panel + alpha + cache + predict)
# ---------------------------------------------------------------------------


def realtime_quotes(date: Optional[str] = None, refresh_token: Optional[str] = None) -> StepResult:
    cmd = [PYTHON, "ths_realtime_quotes.py", "--no-merge-panel"]
    if date:
        cmd += ["--trade-date", date]
    if refresh_token:
        cmd += ["--refresh-token", refresh_token]
    return _run("realtime_quotes", cmd, BASE_DIR)


def jq_fundamentals(last_days=None, start=None, end=None, today=False) -> StepResult:
    cmd = [PYTHON, "data_daily/jq_stock_fundamentals.py"] + _date_args(last_days, start, end, today)
    return _run("jq_fundamentals", cmd, BASE_DIR, env=_jq_env())


def merge_panel(last_days=None, start=None, end=None, today=False, overwrite=True) -> StepResult:
    cmd = [PYTHON, "data_daily/jq_stock_daily.py", "--source", "jq-daily", "--append"]
    cmd += _date_args(last_days, start, end, today)
    if overwrite:
        cmd.append("--overwrite")
    return _run("merge_panel", cmd, BASE_DIR)


def alpha_incremental(target_date: Optional[str] = None, overwrite=True, workers=6) -> StepResult:
    cmd = [PYTHON, "run_alphas191_incremental.py", "--workers", str(workers), "--alpha-from-cache"]
    u = os.environ.get("ALPHA_UNIVERSE")
    if u:
        cmd += ["--universe", u]
    if target_date:
        cmd += ["--target-date", target_date]
    if overwrite:
        cmd.append("--overwrite")
    return _run("alpha_incremental", cmd, os.path.join(BASE_DIR, "factor_gen"))


def cache_update(dates="latest", overwrite=True, workers=6) -> StepResult:
    cmd = [PYTHON, "factor_cache_update.py", "--dates", dates, "--workers", str(workers)]
    if overwrite:
        cmd.append("--overwrite")
    return _run("cache_update", cmd, os.path.join(BASE_DIR, "factor_gen"))


def predict(
    top=5,
    start_date="2025-01-01",
    end_date="2026-12-31",
    vol_lambda=0.0,
    future_days=1,
    out="data/predict/predict_linear.csv",
) -> StepResult:
    cmd = [
        PYTHON, "factor_predict.py",
        "--top", str(top),
        "--start-date", start_date,
        "--end-date", end_date,
        "--vol-lambda", str(vol_lambda),
        "--future-days", str(future_days),
        "--out", out,
    ]
    return _run("predict", cmd, os.path.join(BASE_DIR, "factor_gen"))


# ---------------------------------------------------------------------------
# Postclose workflow steps (聚宽覆盖同花顺快照)
# ---------------------------------------------------------------------------


def postclose_jq_daily(last_days=None, start=None, end=None, today=False) -> StepResult:
    cmd = [PYTHON, "data_daily/jqdata_daily.py"] + _date_args(last_days, start, end, today)
    return _run("postclose_jq_daily", cmd, BASE_DIR, env=_jq_env())


def postclose_index(last_days=None, start=None, end=None, today=False) -> StepResult:
    cmd = [PYTHON, "data_daily/jq_index_daily.py", "--append"] + _date_args(last_days, start, end, today)
    return _run("postclose_index", cmd, BASE_DIR, env=_jq_env())


def postclose_fundamentals(last_days=None, start=None, end=None, today=False) -> StepResult:
    cmd = [PYTHON, "data_daily/jq_stock_fundamentals.py"] + _date_args(last_days, start, end, today)
    return _run("postclose_fundamentals", cmd, BASE_DIR, env=_jq_env())


def postclose_panel(last_days=None, start=None, end=None, today=False) -> StepResult:
    cmd = [PYTHON, "data_daily/jq_stock_daily.py", "--source", "jq-daily", "--append"]
    cmd += _date_args(last_days, start, end, today)
    return _run("postclose_panel", cmd, BASE_DIR)


def postclose_sentiment(last_days=None, start=None, end=None, today=False, universe="csi300") -> StepResult:
    """沪深300 情绪指标（融资融券/涨停占比/成交额等）→ sentiment_daily.csv。

    大盘择时页只用 csi300。融资融券常滞后 1 日，未指定区间时回看 JQ_LAST_DAYS（默认 5）
    个交易日，把前几日空着的融资列补上。
    """
    if start is None and end is None and last_days is None:
        last_days = int(os.environ.get("JQ_LAST_DAYS", "5") or 5)
        today = False
    cmd = [PYTHON, "data_daily/jq_sentiment_daily.py", "--universe", universe]
    cmd += _date_args(last_days, start, end, today)
    return _run("postclose_sentiment", cmd, BASE_DIR, env=_jq_env())


def regen_timing_report() -> StepResult:
    """把最新情绪+指数嵌入 docs/sentiment_timing_study/echarts_report.html（大盘择时页）。"""
    cmd = [PYTHON, "scripts/regen_echarts_report.py"]
    return _run("regen_timing_report", cmd, BASE_DIR)


# ---------------------------------------------------------------------------
# Analysis data prep — extracts last-day picks + OHLC + key factors → JSON
# ---------------------------------------------------------------------------

# Interpretable factors (original alpha names) + plain-language meaning, ordered
# by typical |coef| in linear_weights.json. Keep in sync with reference.md.
KEY_FACTORS = [
    ("alpha046", "均线是否高于现价 (MA3+MA6+MA12+MA24)/(4*close)"),
    ("alpha015", "开盘缺口 open/前收-1（高开/低开幅度）"),
    ("alpha168", "是否缩量 -vol/MA20vol"),
    ("alpha171", "收盘位置+开盘幂加权"),
    ("alpha185", "实体相对大小 -1*(1-open/close)^2"),
    ("alpha191", "量价配合+收盘在中枢下 corr(MA20量,low,5)+(H+L)/2-close"),
    ("alpha134", "12日涨幅带量 (close-前12日close)/前12日close*volume"),
    ("alpha198", "昨日涨跌方向×近20日最大波动"),
    ("alpha135", "20日收益的平滑"),
    ("alpha205", "收盘相对vwap log((H+L+C)/(3*vwap))"),
    ("alpha120", "收盘相对vwap rank(vwap-close)/rank(vwap+close)"),
    ("alpha002", "收盘位置一日变化"),
    ("alpha111", "放量×收盘位置的快慢均线差"),
    ("alpha183", "24日收盘偏离均值幅度"),
    ("alpha122", "长期趋势变化率 三重SMA(log close)"),
]


def prepare_analysis(date: Optional[str] = None, out: Optional[str] = None) -> StepResult:
    """Read predict_linear.csv + jq panel, emit a compact JSON for the analysis agent.

    Output: data/analysis_input_YYYYMMDD.json with {date, index_pct, picks:[{
    code, name, industry, mcap, predicted, actual_next_day, ohlc:{open,high,low,close,
    prev_close, pct}, factors:{alpha_name: value, ...}}]}.
    """
    import json
    import pandas as pd

    pred_path = os.path.join(BASE_DIR, "data", "predict", "predict_linear.csv")
    panel_path = os.path.join(BASE_DIR, "data", "csi800_jq_stock_daily.csv")
    if not os.path.exists(pred_path):
        return StepResult(False, "prepare_analysis", 1, [], BASE_DIR, "", 0.0, f"missing {pred_path}")

    df = pd.read_csv(pred_path, encoding="utf-8-sig")
    df["dt"] = pd.to_datetime(df["dt"]).astype(str)
    if date is None:
        date = sorted(df["dt"].unique())[-1]
    day = df[df["dt"] == date].sort_values("predicted_future_return", ascending=False)
    if day.empty:
        return StepResult(False, "prepare_analysis", 1, [], BASE_DIR, "", 0.0, f"no rows for {date}")

    # OHLC from jq panel
    ohlc_map: dict = {}
    if os.path.exists(panel_path):
        pan = pd.read_csv(panel_path, encoding="utf-8-sig", low_memory=False)
        pan["dt"] = pd.to_datetime(pan["dt"].astype(str).str[:10]).astype(str)
        cols = ["开盘价(元)", "最高价(元)", "最低价(元)", "收盘价(元)", "涨跌幅(%)"]
        for _, r in day.iterrows():
            code = r["代码"]
            rows = pan[(pan["dt"] == date) & (pan["代码"] == code)]
            if not rows.empty:
                x = rows.iloc[0]
                prev = pan[(pan["dt"] < date) & (pan["代码"] == code)].sort_values("dt").tail(1)
                ohlc_map[code] = {
                    "open": float(x["开盘价(元)"]),
                    "high": float(x["最高价(元)"]),
                    "low": float(x["最低价(元)"]),
                    "close": float(x["收盘价(元)"]),
                    "pct": float(x["涨跌幅(%)"]),
                    "prev_close": float(prev.iloc[0]["收盘价(元)"]) if not prev.empty else None,
                    "prev_pct": float(prev.iloc[0]["涨跌幅(%)"]) if not prev.empty else None,
                }

    picks = []
    for _, r in day.iterrows():
        factors = {}
        for name, _meaning in KEY_FACTORS:
            if name in r.index:
                v = r[name]
                try:
                    factors[name] = None if pd.isna(v) else float(v)
                except (TypeError, ValueError):
                    factors[name] = None
        picks.append({
            "code": str(r["代码"]),
            "name": str(r.get("股票名称", "")),
            "industry": str(r.get("行业类型", "")),
            "mcap_wan": float(r["总市值(万元)"]) if "总市值(万元)" in r.index and not pd.isna(r["总市值(万元)"]) else None,
            "predicted_future_return": float(r["predicted_future_return"]) if not pd.isna(r["predicted_future_return"]) else None,
            "actual_next_day": float(r["第二天真实收益率"]) if "第二天真实收益率" in r.index and not pd.isna(r["第二天真实收益率"]) else None,
            "turnover": float(r["换手率(%)"]) if "换手率(%)" in r.index and not pd.isna(r["换手率(%)"]) else None,
            "momentum_20d": float(r["个股动量_20d"]) if "个股动量_20d" in r.index and not pd.isna(r["个股动量_20d"]) else None,
            "index_beta1": float(r["指数残差b1"]) if "指数残差b1" in r.index and not pd.isna(r["指数残差b1"]) else None,
            "ohlc": ohlc_map.get(str(r["代码"]), {}),
            "factors": factors,
        })

    index_pct = float(day["指数涨跌幅"].iloc[0]) if "指数涨跌幅" in day.columns and not pd.isna(day["指数涨跌幅"].iloc[0]) else None
    payload = {
        "date": date,
        "index_pct": index_pct,
        "key_factor_meanings": dict(KEY_FACTORS),
        "picks": picks,
    }

    out_path = out or os.path.join(BASE_DIR, "data", f"analysis_input_{date}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    return StepResult(
        ok=True, step="prepare_analysis", exit_code=0, cmd=[], cwd=BASE_DIR, log="",
        duration_sec=0.0,
        tail=f"wrote {out_path} ({len(picks)} picks for {date})",
        extra={"out_path": out_path, "date": date, "n_picks": len(picks)},
    )


# ---------------------------------------------------------------------------
# Workflow orchestration: run a sequence, stop on first failure, return all results
# ---------------------------------------------------------------------------


def _run_workflow(name: str, steps: list) -> dict:
    """steps: list of () -> StepResult. Stops on first failure."""
    results = []
    for fn in steps:
        r = fn()
        results.append(r.as_dict())
        if not r.ok:
            with open(_log_path(), "a", encoding="utf-8") as f:
                f.write(f"\n[{name}] ABORTED at step '{r.step}' (exit {r.exit_code})\n")
            break
    return {"workflow": name, "ok": all(r["ok"] for r in results), "steps": results}


def workflow_realtime(date: Optional[str] = None, refresh_token: Optional[str] = None) -> dict:
    """盘中实时：同花顺实时 → 聚宽基本面 → merge panel → alpha → cache → predict."""
    return _run_workflow("workflow_realtime", [
        lambda: realtime_quotes(date=date, refresh_token=refresh_token),
        lambda: jq_fundamentals(last_days=1),
        lambda: merge_panel(last_days=1, overwrite=True),
        lambda: alpha_incremental(target_date=date, overwrite=True),
        lambda: cache_update(overwrite=True),
        lambda: predict(),
    ])


def workflow_postclose(start: Optional[str] = None, end: Optional[str] = None,
                       last_days: Optional[int] = None) -> dict:
    """盘后聚宽覆盖：jq_daily → index → fundamentals → panel → alpha → cache →
    predict → 情绪指标 → 大盘择时报告。

    默认覆盖当天；补跑用 start/end 或 last_days。
    情绪/择时固定 csi300（页面不跟选股池走）；未指定区间时情绪回看 5 日以补融资滞后。
    """
    use_today = not (start or end or last_days)
    sent_last_days = last_days if last_days is not None else (int(os.environ.get("JQ_LAST_DAYS", "5") or 5) if use_today else None)
    return _run_workflow("workflow_postclose", [
        lambda: postclose_jq_daily(start=start, end=end, last_days=last_days, today=use_today),
        lambda: postclose_index(start=start, end=end, last_days=last_days, today=use_today),
        lambda: postclose_fundamentals(start=start, end=end, last_days=last_days, today=use_today),
        lambda: postclose_panel(start=start, end=end, last_days=last_days, today=use_today),
        lambda: alpha_incremental(overwrite=True),
        lambda: cache_update(overwrite=True),
        lambda: predict(),
        lambda: postclose_sentiment(start=start, end=end, last_days=sent_last_days, today=False),
        lambda: regen_timing_report(),
    ])


def workflow_analyze(date: Optional[str] = None) -> dict:
    """工作流 C 的数据准备：prepare_analysis → 返回 JSON 路径供 agent 读。"""
    r = prepare_analysis(date=date)
    return {"workflow": "workflow_analyze", "ok": r.ok, "steps": [r.as_dict()],
            "out_path": r.extra.get("out_path"), "date": r.extra.get("date")}
