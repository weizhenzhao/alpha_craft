---
name: alpha-craft-pipeline
description: >-
  alpha_craft 量化选股流水线的编排与末日预测分析。调用 alpha-craft MCP server 的
  realtime_quotes / alpha_incremental / cache_update / predict / prepare_analysis 等
  tool 执行盘后聚宽覆盖、以及分析 data/predict/predict_linear.csv 最后一天的选股。
  生产只跑盘后（17:00），不跑盘中。当用户提到"分析今天/末日的预测""盘后覆盖补数据"
  "alpha_craft 流水线""选股分析""超跌反弹"或想重跑某天因子时使用本 skill。
  仅当用户明确要求「盘中实时」时才调用 workflow_realtime。
---

# alpha_craft 流水线编排与选股分析

## 如果你是被脚本启动的 agent（非交互式）

请**先完整读本文件**再执行任何动作。你的 MCP 工具集是 `alpha-craft` server（stdio），
工具名以 `alpha_craft.` 为前缀但调用时只用短名（如 `prepare_analysis`）。若工具不可用，
用 Read 工具读 `data/analysis_input_*.json` 和 `data/predict/predict_linear.csv` 直接分析。

## 三个工作流

**生产只跑盘后，不跑盘中。** crontab / 日更只调度工作流 B。用户没有明确说「盘中实时」时，不要调用 `workflow_realtime`。

### 工作流 A — 盘中实时预测（默认不跑，仅用户明确要求时）

一键调用：
```
workflow_realtime(date=None)
```
或分步（便于单步重跑 / 定位失败）：
1. `realtime_quotes(date?)` — 同花顺实时快照
2. `jq_fundamentals(last_days=1)` — 聚宽基本面
3. `merge_panel(last_days=1, overwrite=True)` — 合并 panel
4. `alpha_incremental(target_date?, overwrite=True)` — 增量算 125 个 alpha191
5. `cache_update(overwrite=True)` — 更新 factor_values.parquet
6. `predict()` — 写 data/predict/predict_linear.csv

### 工作流 B — 盘后聚宽覆盖（每个交易日 17:00 由 crontab 触发；生产日更）

一键调用：
```
workflow_postclose(start?, end?, last_days?)   # 不传 = 当天
```
分步：`postclose_jq_daily` → `postclose_index` → `postclose_fundamentals` →
`postclose_panel` → `alpha_incremental` → `cache_update` → `predict` →
`postclose_sentiment` → `regen_timing_report`。
聚宽数据覆盖盘中同花顺快照后重算因子并重预测，并刷新 viz「大盘择时」页（固定 csi300）。

### 工作流 C — 分析 data/predict/predict_linear.csv 最后一天的选股

1. 调 `prepare_analysis(date?)`（不传 date = 末日），拿到
   `data/analysis_input_YYYYMMDD.json` 路径。
2. 用 Read 读该 JSON。其中每只票含 `ohlc`（含 `prev_close`/`prev_pct`）、
   `factors`（15 个可解释因子值）、`key_factor_meanings`（因子含义）、
   `predicted_future_return`、`actual_next_day`、行业、市值、换手率、20日动量。
3. **严格按下面的 5 条规则产出分析**（逐字遵守，不要抽象化）。

## 工作流 C 的分析规则（逐字遵守）

1. 每天一个表格，列出当天入选的股票；
2. 用文字描述行业走势，不堆数字；
3. 用具体因子含义来解释（比如"近期均价是否高于现价""是否低开高走""是否缩量"），避免"反转信号强/弱"这类抽象说法；
4. 注意模型本质是"超跌反弹"：多数入选股在信号当天是下跌的，模型预测的是次日修复；
5. 有行情数据时先核对 OHLC，避免再出现"低开高走"这种与实际 K 线矛盾的错误。

## 工作流 C 的执行要点

- **先核对 OHLC 再下笔**：用 `ohlc.open` vs `ohlc.prev_close` 判断高开/低开；
  `ohlc.high`/`ohlc.low`/`ohlc.close` 判断上影/下影/实体；
  `ohlc.pct` 是当日涨跌。K 线描述必须与这些数值一致，禁止臆断"低开高走"。
- **因子值是行业+市值中性化后的残差**：正值 = 该特征高于同行业同市值股票的中位水平，
  不是绝对值。例如 `alpha046>0` = "均线相对现价偏高程度超过同业" = 比同业更超跌。
- **关键因子含义速查**（完整见 reference.md）：
  - `alpha046` (MA3+MA6+MA12+MA24)/(4×close) — 近期均价是否高于现价
  - `alpha015` open/前收-1 — 高开/低开幅度
  - `alpha168` -vol/MA20vol — 是否缩量
  - `alpha191` corr(MA20量,low,5)+(H+L)/2-close — 量价配合+收盘在中枢下
  - `alpha134` 12日涨幅×量 — 12日动量带量
  - `alpha185` -1*(1-open/close)² — 实体相对大小
  - `alpha198` sign(涨跌1日)×近20日最大波动
  - `alpha205` log((H+L+C)/(3×vwap)) — 收盘相对 vwap
  - `个股动量_20d` 过去20日涨幅；`换手率(%)` 当日换手；`指数残差b1` 个股对指数 beta
- **输出结构**：每天一个表格（代码/名称/行业/当日涨跌/K线形态/次日真实收益），
  然后一段行业走势的文字描述，然后逐只用具体因子含义解释为何入选。末日 `actual_next_day`
  为 null 时注明"待出"。
- **超跌反弹底色**：多数入选股信号当天是下跌的；但大涨日模型也会选强势动量股
  （`个股动量_20d` 高、`alpha046` 为负），需如实说明，不要强行套超跌叙事。

## 单步补跑（修复"某天因子全 0"等问题）

若发现某天 alpha 列全 0（`prepare_analysis` 的 factors 全 0），按顺序补跑：
```
alpha_incremental(target_date="YYYY-MM-DD", overwrite=True)
cache_update(dates="YYYY-MM-DD", overwrite=True)
predict()
```
再调 `prepare_analysis(date="YYYY-MM-DD")` 重新分析。

## 详细参考

每个 tool 的完整参数、退出码、常见错误见 [reference.md](reference.md)。
