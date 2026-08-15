"""Chain-trigger the analysis agent after the data pipeline finishes.

Called by orchestrator.sh once `predict` succeeds. Launches a LOCAL Cursor agent
via cursor_sdk that reads the alpha-craft-pipeline skill, runs workflow C
(prepare_analysis + 5-rule analysis), and writes data/analysis_YYYYMMDD.md.

Soft-fail by design: if CURSOR_API_KEY is missing or the agent run fails, this
script logs the error and exits 0 so the data pipeline (already succeeded) is not
rolled back. The analysis can always be re-run interactively in Cursor.

Usage:
    python tools/trigger_analysis.py [--date YYYY-MM-DD]

Env:
    CURSOR_API_KEY     required to launch the agent (Cursor Dashboard → Integrations)
    ALPHA_CRAFT_MODEL  optional, default "auto" (server picks)
    JQ_USER/JQ_PASSWORD passed through to the agent's MCP server env

Exit codes:
    0  agent finished (or soft-skipped due to missing key)
    1  startup failure (CursorAgentError — auth/config/network)
    2  run started but failed (result.status == "error")
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL_REL = ".cursor/skills/alpha-craft-pipeline/SKILL.md"


def _latest_date() -> str:
    import pandas as pd
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "predict", "predict_linear.csv"), encoding="utf-8-sig",
                     usecols=["dt"])
    return sorted(pd.to_datetime(df["dt"]).astype(str).unique())[-1]


def build_prompt(date: str, out_md: str) -> str:
    return f"""你是被脚本启动的 local agent。请按以下步骤执行 alpha_craft 工作流 C，分析 predict_linear.csv 中 {date} 的选股结果：

1. 先用 Read 完整读取 {SKILL_REL}，按其中「工作流 C」和「5 条分析规则」执行。
2. 调用 MCP tool prepare_analysis（date="{date}"）生成分析数据 JSON，再用 Read 读取返回的 out_path。
3. 严格按 SKILL.md 里逐字嵌入的 5 条规则产出分析：每天一个表格 + 行业走势文字 + 逐只具体因子含义解释。
4. 必须先核对 JSON 里每只票的 ohlc（open/prev_close/high/low/close/pct）再描述 K 线，禁止出现与 OHLC 矛盾的「低开高走」等说法。注意因子值是行业+市值中性化后的残差。
5. 把最终分析用 Write 写入 {out_md}（相对项目根的路径），格式为 Markdown。
6. 完成后回复一行：DONE {out_md}

如果 prepare_analysis 返回的 factors 全为 0，说明当天 alpha 未计算，请在 {out_md} 里注明，并建议用 alpha_incremental(target_date="{date}") + cache_update(dates="{date}") + predict 补跑后重试。"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="链式触发 alpha_craft 末日分析 agent")
    p.add_argument("--date", default=None, help="分析日期 YYYY-MM-DD，默认 predict_linear.csv 末日")
    args = p.parse_args(argv)

    date = args.date or _latest_date()
    out_md = os.path.join(BASE_DIR, "data", f"analysis_{date}.md")
    log = os.path.join(BASE_DIR, "logs", f"tools_{_dt.date.today()}.log")

    api_key = os.environ.get("CURSOR_API_KEY")
    if not api_key:
        msg = "[trigger_analysis] CURSOR_API_KEY 未设置，跳过链式分析（数据流水线已成功，不阻塞）"
        print(msg)
        with open(log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        return 0  # soft-skip

    # Lazy import so the script can still run (and soft-skip) if cursor_sdk isn't installed
    try:
        from cursor_sdk import Agent, AgentOptions, LocalAgentOptions, CursorAgentError
        from cursor_sdk.types import StdioMcpServerConfig
    except Exception as e:
        msg = f"[trigger_analysis] cursor_sdk 不可用({e})，跳过链式分析"
        print(msg); 
        with open(log, "a", encoding="utf-8") as f: f.write(msg + "\n")
        return 0

    mcp_env = {"INDUSTRY_SOURCE": "sw", "PATH": "/root/miniconda3/bin:" + os.environ.get("PATH", "")}
    if os.environ.get("JQ_USER"): mcp_env["JQ_USER"] = os.environ["JQ_USER"]
    if os.environ.get("JQ_PASSWORD"): mcp_env["JQ_PASSWORD"] = os.environ["JQ_PASSWORD"]

    options = AgentOptions(
        api_key=api_key,
        model=os.environ.get("ALPHA_CRAFT_MODEL", "auto"),
        local=LocalAgentOptions(cwd=BASE_DIR, setting_sources=[]),  # inline-only, no ambient skill auto-load
        mcp_servers={
            "alpha-craft": StdioMcpServerConfig(
                command="/root/miniconda3/bin/python",
                args=["-m", "tools.mcp_server"],
                cwd=BASE_DIR,
                env=mcp_env,
            )
        },
    )

    prompt = build_prompt(date, os.path.relpath(out_md, BASE_DIR))
    print(f"[trigger_analysis] 启动 local agent 分析 {date}，输出 → {out_md}")
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n[{_dt.datetime.now().strftime('%H:%M:%S')}] trigger_analysis: date={date} out={out_md}\n")

    try:
        result = Agent.prompt(prompt, options)
    except CursorAgentError as e:
        msg = f"[trigger_analysis] 启动失败: {e.message} (retryable={e.is_retryable})"
        print(msg, file=sys.stderr)
        with open(log, "a", encoding="utf-8") as f: f.write(msg + "\n")
        return 1

    status = getattr(result, "status", None)
    text = getattr(result, "result", "") or ""
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"[trigger_analysis] status={status} len={len(text)}\n")

    if status == "error":
        print(f"[trigger_analysis] agent 运行失败 (status=error)", file=sys.stderr)
        return 2

    # The agent should have written out_md itself via Write; if it returned text, also persist as fallback.
    if not os.path.exists(out_md) and text:
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[trigger_analysis] agent 未显式写文件，已把返回文本落到 {out_md}")
    else:
        print(f"[trigger_analysis] 完成，分析见 {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
