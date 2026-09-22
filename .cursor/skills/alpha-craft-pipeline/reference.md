# alpha-craft-pipeline — Tool 参考

每个 MCP tool 的参数、返回字段、常见错误。CLI 子命令同名（`python -m tools.cli <name>`）。
所有步骤日志写 `logs/tools_YYYYMMDD.log`，返回 `tail` 字段含末 2000 字符。

## 通用返回结构

```
{ok, step, exit_code, cmd, cwd, log, duration_sec, tail, ...extra}
```
workflow_* 返回 `{workflow, ok, steps:[...], ...}`，`ok` 全步成功才为 true，任一步失败即中止。

## realtime_quotes(date?, refresh_token?)

- 同花顺实时快照 → `data_daily/jq_daily/行情序列YYYYMMDD.xlsx` + 指数合并到 `data/csi800_jq_index_daily.csv`
- 仅交易时段有效；非交易时段/网络问题会失败（exit≠0）
- `refresh_token` 不传用 `ths_realtime_quotes.py` 内置

## jq_fundamentals(last_days=1, start?, end?, today=False)

- 聚宽基本面 → `data_daily/jq_fundamentals/基本面序列YYYYMMDD.csv`
- date 优先级：start/end > last_days > today > last_days=1
- 需要 `JQ_USER`/`JQ_PASSWORD`（可写在项目根 `jq_credentials.local.env`，或用环境变量）

## merge_panel(last_days=1, start?, end?, today=False, overwrite=True)

- `jq_stock_daily.py --source jq-daily --append` → `data/csi800_jq_stock_daily.csv`
- `overwrite=True` 覆盖同日已有行（实时口径，盘中同日多次跑用）；盘后用 `postclose_panel`（不 overwrite）

## alpha_incremental(target_date?, overwrite=True, workers=16)

- `run_alphas191_incremental.py`，125 个 alpha191 + alpha205
- `target_date` 指定时只算那一天；不传用数据最新日期
- `overwrite=True` 覆盖同日已有因子行
- **依赖**：`data/csi800_jq_stock_daily.csv` 与 `data/csi800_jq_index_daily.csv` 已有对应日期
- 输出：`alphas/Alphas191/2026/<alpha名>.csv` 追加一行

## cache_update(dates="latest", overwrite=True, workers=16)

- `factor_cache_update.py` → `factor_cache/factor_values.parquet`
- `dates` = `latest` 或 `YYYY-MM-DD,YYYY-MM-DD`
- `latest`：只全量重算**最新交易日**；前一交易日若已在缓存则**仅回填 future_return**（不重算因子，避免历史持仓漂移）
- **关键陷阱**：alpha CSV 缺失的日期，alpha 列会被 left join 成 NaN → `fillna(0)` → 全 0。
  调本 tool 前必须先 `alpha_incremental(target_date=...)` 补算。
- 步骤（重建日）：MAD 截断 → 行业/市值中性化 → 加辅助特征(成交量/换手/PE/市值/净利润/营收/净资产/动量/指数beta) → 追加

## predict(top=5, start_date="2025-01-01", end_date="2026-12-31", vol_lambda=0, future_days=1, out="data/predict_linear.csv")

- `factor_predict.py` → 每天 predicted 最高的 top 只写入 CSV
- 末日 `第二天真实收益率` 通常为 null（下一交易日未到）
- 列顺序：dt, 代码, 股票名称, b0, b1, 行业类型, 总市值, predicted_future_return, 第二天真实收益率,
  alpha192…alpha205, 成交量, 换手率, PE, 总市值, 净利润, 营业收入, 净资产, 个股动量_5d, 个股动量_20d, 指数残差b1, 指数涨跌幅

## postclose_jq_daily / postclose_index / postclose_fundamentals / postclose_panel

- 盘后聚宽口径，默认 `today=True`（当天）；补跑用 start/end 或 last_days
- `postclose_panel` 不 overwrite（聚宽是正式口径，直接 append/覆盖由脚本内部按日期去重处理）
- 4 步完成后接 `alpha_incremental` → `cache_update` → `predict` →
  `postclose_sentiment` → `regen_timing_report`（见 workflow_postclose）

## postclose_sentiment(last_days?, start?, end?, today=False)

- `jq_sentiment_daily.py --universe csi300` → `data/csi300_jq/csi300_sentiment_daily.csv`
- 大盘择时页只用沪深300；未指定区间时回看 5 个交易日（融资融券常滞后 1 日）
- 依赖聚宽 `get_mtss` / `get_price`

## regen_timing_report()

- `scripts/regen_echarts_report.py`，把情绪+指数嵌入
  `docs/sentiment_timing_study/echarts_report.html`（viz「大盘择时」iframe）
- 依赖：`csi300_sentiment_daily.csv`、`csi300_jq_index_daily.csv`、`csi300_jq_stock_daily.csv`
- 净值曲线比价格少一天（需要次日收益）

## prepare_analysis(date?)

- 读 `predict_linear.csv` 取末日（或指定日）5 只 + `csi800_jq_stock_daily.csv` 的 OHLC
- 输出 `data/analysis_input_YYYYMMDD.json`：
  ```
  {date, index_pct, key_factor_meanings:{alpha名:含义}, picks:[{
    code, name, industry, mcap_wan, predicted_future_return, actual_next_day,
    turnover, momentum_20d, index_beta1,
    ohlc:{open,high,low,close,pct,prev_close,prev_pct},
    factors:{alpha046:..., alpha015:..., ...15个}
  }]}
  ```
- 若某只票 panel 里没该日 OHLC，`ohlc={}`（应在分析里标注数据缺失而非臆断）

## workflow_realtime(date?, refresh_token?)

工作流 A，6 步串行，任一失败中止。生产不调度；仅用户明确要求盘中时使用。

## workflow_postclose(start?, end?, last_days?)

工作流 B，9 步串行。不传参 = 当天。生产日更入口（crontab / `daily_pipeline.sh` / `orchestrator.sh`）。

## workflow_analyze(date?)

调 `prepare_analysis` 并返回 `out_path`。agent 读完 JSON 后按 SKILL.md 的 5 条规则分析。

## 常见错误

| 现象 | 原因 | 修复 |
|---|---|---|
| 某天 alpha 全 0 | 当天 `alpha_incremental` 没跑，cache_update 把缺失填 0 | `alpha_incremental(target_date=该日)` → `cache_update(dates=该日)` → `predict` |
| jq 步骤 auth 失败 | `JQ_USER`/`JQ_PASSWORD` 未设/错误 | 设环境变量 |
| realtime_quotes 失败 | 非交易时段 / refresh_token 过期 | 生产不跑盘中；仅手动调用时检查 token |
| predict 末日 actual 为 null | 下一交易日未到 | 正常，等下个交易日收盘后自动回填 |
| MCP tool 不存在 | server 没注册 / 没重启 | 检查 `.cursor/mcp.json`，重启 Cursor |

## 环境变量

- `JQ_USER` / `JQ_PASSWORD` — 聚宽账号（jq_* 步骤必需）
- `THS_REFRESH_TOKEN` — 同花顺 token（可选，不传用内置）
- `CURSOR_API_KEY` — 链式触发分析时 `trigger_analysis.py` 必需
- `INDUSTRY_SOURCE=sw` — 申万一级行业（默认已设）
- `ALPHA_CRAFT_PYTHON` — 自定义 python 路径，默认 `/root/miniconda3/bin/python3`
