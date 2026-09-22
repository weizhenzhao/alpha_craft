"""MCP server exposing alpha_craft pipeline steps as tools.

Transport: stdio. Runs the same `tools.steps` functions the CLI uses, so agent
and crontab never drift.

Run standalone:
    python -m tools.mcp_server

Registered by .cursor/mcp.json so Cursor agents can call these tools directly.
Any other MCP client (Claude Desktop, Claude Code, Continue, Cline) can register
the same stdio command in its own config.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from tools import steps as S

mcp = FastMCP("alpha-craft")


# --- Realtime workflow steps ------------------------------------------------


@mcp.tool()
def realtime_quotes(date: str | None = None, refresh_token: str | None = None) -> dict:
    """同花顺实时行情快照（盘中）。写 data_daily/jq_daily/行情序列YYYYMMDD.xlsx + 指数 csv。

    Args:
        date: 交易日 YYYY-MM-DD，默认今天（非交易日取最近一个）
        refresh_token: 同花顺 refresh_token，默认用脚本内置
    Returns: {ok, exit_code, step, cmd, log, duration_sec, tail}
    """
    return S.realtime_quotes(date=date or None, refresh_token=refresh_token or None).as_dict()


@mcp.tool()
def jq_fundamentals(last_days: int | None = 1, start: str | None = None,
                    end: str | None = None, today: bool = False) -> dict:
    """聚宽基本面 csv（jq_stock_fundamentals.py）。date 优先级: start/end > last_days > today > last_days=1。"""
    return S.jq_fundamentals(last_days=last_days, start=start, end=end, today=today).as_dict()


@mcp.tool()
def merge_panel(last_days: int | None = 1, start: str | None = None, end: str | None = None,
                today: bool = False, overwrite: bool = True) -> dict:
    """合并股票 panel（jq_stock_daily.py --source jq-daily --append）。overwrite=True 覆盖同日已有行（实时口径）。"""
    return S.merge_panel(last_days=last_days, start=start, end=end, today=today, overwrite=overwrite).as_dict()


@mcp.tool()
def alpha_incremental(target_date: str | None = None, overwrite: bool = True, workers: int = 6) -> dict:
    """增量计算 alpha191 因子（run_alphas191_incremental.py）。125 个因子 + alpha205。

    target_date 指定时只算那一天；overwrite=True 覆盖同日已有因子行（盘中同日行情变化时用）。
    """
    return S.alpha_incremental(target_date=target_date or None, overwrite=overwrite, workers=workers).as_dict()


@mcp.tool()
def cache_update(dates: str = "latest", overwrite: bool = True, workers: int = 6) -> dict:
    """增量更新 factor_cache/factor_values.parquet（factor_cache_update.py）。

    dates='latest' 或 'YYYY-MM-DD,YYYY-MM-DD'。
    latest：只全量重算最新交易日；前一交易日若已在缓存则仅回填 future_return（不重算因子，避免历史持仓漂移）。
    overwrite=True 时强制覆盖重算最新交易日（仍不影响前一日的因子冻结回填）。
    注意：alpha CSV 缺失的日期，alpha 列会被填 0（即 2026-07-10 全 0 的根因）——
    调本工具前请先调 alpha_incremental 补算对应日期。
    """
    return S.cache_update(dates=dates, overwrite=overwrite, workers=workers).as_dict()


@mcp.tool()
def predict(top: int = 5, start_date: str = "2025-01-01", end_date: str = "2026-12-31",
            vol_lambda: float = 0.0, future_days: int = 1, out: str = "data/predict/predict_linear.csv") -> dict:
    """收益预测（factor_predict.py）→ data/predict/predict_linear.csv，每天保留 predicted 最高的 top 只。"""
    return S.predict(top=top, start_date=start_date, end_date=end_date,
                     vol_lambda=vol_lambda, future_days=future_days, out=out).as_dict()


# --- Postclose workflow steps -----------------------------------------------


@mcp.tool()
def postclose_jq_daily(last_days: int | None = None, start: str | None = None,
                       end: str | None = None, today: bool = True) -> dict:
    """盘后聚宽日频 xlsx（jqdata_daily.py），覆盖盘中同花顺快照。默认当天。"""
    return S.postclose_jq_daily(last_days=last_days, start=start, end=end, today=today).as_dict()


@mcp.tool()
def postclose_index(last_days: int | None = None, start: str | None = None,
                    end: str | None = None, today: bool = True) -> dict:
    """盘后聚宽中证800 指数日频增量（jq_index_daily.py --append），覆盖同花顺实时。默认当天。"""
    return S.postclose_index(last_days=last_days, start=start, end=end, today=today).as_dict()


@mcp.tool()
def postclose_fundamentals(last_days: int | None = None, start: str | None = None,
                           end: str | None = None, today: bool = True) -> dict:
    """盘后聚宽基本面 csv 增量。默认当天。"""
    return S.postclose_fundamentals(last_days=last_days, start=start, end=end, today=today).as_dict()


@mcp.tool()
def postclose_panel(last_days: int | None = None, start: str | None = None,
                    end: str | None = None, today: bool = True) -> dict:
    """盘后合并股票 panel（聚宽数据，不 overwrite）。默认当天。"""
    return S.postclose_panel(last_days=last_days, start=start, end=end, today=today).as_dict()


@mcp.tool()
def postclose_sentiment(last_days: int | None = None, start: str | None = None,
                        end: str | None = None, today: bool = False) -> dict:
    """盘后拉沪深300情绪指标（jq_sentiment_daily.py）→ csi300_sentiment_daily.csv。

    大盘择时页只用 csi300。未指定区间时回看 5 个交易日（融资融券常滞后 1 日）。
    """
    return S.postclose_sentiment(last_days=last_days, start=start, end=end, today=today).as_dict()


@mcp.tool()
def regen_timing_report() -> dict:
    """把最新情绪+指数嵌入 docs/sentiment_timing_study/echarts_report.html（viz 大盘择时页）。"""
    return S.regen_timing_report().as_dict()


# --- Analysis data prep -----------------------------------------------------


@mcp.tool()
def prepare_analysis(date: str | None = None) -> dict:
    """抽取 predict_linear.csv 末日（或指定日）5 只入选股 + OHLC + 关键因子值 → JSON。

    输出 data/analysis_input_YYYYMMDD.json，含每只票的 OHLC（含前一日收/涨跌）、
    15 个可解释因子值及含义、行业、市值、预测值、次日真实收益。供工作流 C 分析用。
    """
    return S.prepare_analysis(date=date or None).as_dict()


# --- Workflow orchestration -------------------------------------------------


@mcp.tool()
def workflow_realtime(date: str | None = None, refresh_token: str | None = None) -> dict:
    """工作流 A（盘中实时，6 步，生产不调度）：realtime_quotes → jq_fundamentals → merge_panel →
    alpha_incremental → cache_update → predict。任一步失败则中止并返回已完成步骤结果。"""
    return S.workflow_realtime(date=date or None, refresh_token=refresh_token or None)


@mcp.tool()
def workflow_postclose(start: str | None = None, end: str | None = None,
                       last_days: int | None = None) -> dict:
    """工作流 B（盘后聚宽覆盖，9 步）：postclose_jq_daily → postclose_index →
    postclose_fundamentals → postclose_panel → alpha_incremental → cache_update →
    predict → postclose_sentiment → regen_timing_report。
    默认覆盖当天；补跑用 start/end 或 last_days。情绪/择时固定 csi300。"""
    return S.workflow_postclose(start=start or None, end=end or None, last_days=last_days)


@mcp.tool()
def workflow_analyze(date: str | None = None) -> dict:
    """工作流 C 的数据准备：prepare_analysis → 返回 JSON 路径供 agent 读取并按 5 条规则分析。"""
    return S.workflow_analyze(date=date or None)


if __name__ == "__main__":
    mcp.run()
