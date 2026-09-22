# Alpha Craft — A 股量化选股系统

Alpha Craft 是一套面向 A 股市场的**量化选股流水线**，覆盖从数据采集、因子计算、模型训练、每日预测到可视化分析的全链路。系统以 Alpha191 因子库为基础，结合滚动线性回归与新闻情感分析，生成每日 Top-N 选股清单，并通过 Web 仪表盘进行可视化复盘。

---

## 目录

- [项目结构](#项目结构)
- [核心流程](#核心流程)
- [启动脚本](#启动脚本)
- [Web 可视化界面](#web-可视化界面)
- [环境变量与配置](#环境变量与配置)
- [快速开始](#快速开始)

---

## 项目结构

```
alpha_craft/
├── daily_pipeline.sh                  # 盘后日更主流水线（拉数→因子→缓存→预测→情绪→择时）
├── live_pipeline.sh                   # 实盘一键入口：daily/buy/sell/status/ping/test_order
├── live_daemon.py                     # 实盘常驻调度（时钟+当日锁+重试+急停；到点调 live_pipeline.sh）
├── qmt_client.py                      # QMT HTTP 客户端（X-Token，默认 http://10.211.55.5:10086）
├── crontab_daily_pipeline.example     # crontab 示例
├── requirements.txt                    # Python 依赖
│
├── factor_gen/                         # ★ 核心：因子计算 / 训练 / 预测
│   ├── factor_calculate.py             #   Alpha 表达式计算引擎
│   ├── factor_train_raw.py             #   全量因子缓存构建（中性化 → Z-score → 线性回归）
│   ├── factor_predict.py               #   加载权重 → 预测次日收益 → Top-N 选股（predict_range/predict_latest 内存直算）
│   ├── factor_cache_update.py          #   增量更新 parquet 缓存（不重训）
│   ├── rolling_train.py                #   滚动重训（5 天节奏，250 天窗口）
│   ├── run_alphas191.py                #   Alpha191 全量批量计算（多进程）
│   ├── run_alphas191_incremental.py   #   Alpha191 增量计算（仅最新交易日，--alpha-from-cache 按缓存列）
│   ├── alphas_func.py                  #   Alpha191 数学原语（Log/Delta/Corr/Rank…）
│   ├── industry_neutralize.py          #   行业 + log(市值) 中性化
│   ├── qmt_trader.py                   #   QMT 下单执行（predict/buy/sell/status/ping/cancel_all/test_order）
│   ├── _bt_demo.py                     #   backtrader 生产版回测（内存直算预测，输出 QMT 风格报告）
│   ├── eval_holding_periods.py          #   多持有期 IC/IR 评估
│   └── ...                              #   其他数据工具 / 研究因子实验
│
├── tools/                              # ★ 编排层：步骤定义 / CLI / MCP Server
│   ├── steps.py                        #   所有流水线步骤的单一真相源
│   ├── cli.py                          #   命令行调度器（JSON 输出）
│   ├── mcp_server.py                   #   FastMCP stdio server（Cursor 集成）
│   ├── trigger_analysis.py             #   预测后触发 Cursor agent 分析
│   └── orchestrator.sh                 #   crontab 入口：workflow + 可选分析
│
├── data_daily/                         # ★ 数据采集层（JoinQuant + iFinD）
│   ├── jq_common.py                    #   中心枢纽：universe/路径/认证/I/O
│   ├── jq_stock_daily.py               #   合并行情 + 基本面 → 股票面板
│   ├── jq_stock_fundamentals.py        #   JQ 基本面数据
│   ├── jq_index_daily.py               #   指数日线 CSV
│   ├── jqdata_daily.py                 #   日线 OHLCV xlsx 导出
│   ├── jq_realtime_quotes.py           #   JQ 1 分钟实时 → 日线聚合
│   └── ...                              #   其他数据工程脚本
│
├── viz/                                # ★ Web 可视化仪表盘
│   ├── index.html                      #   开发入口（加载 ESM /app/main.js）
│   ├── server.py                       #   Python HTTP 服务 + REST API
│   ├── build.mjs / build.py            #   打包脚本（esbuild / 纯 Python）
│   ├── plotly.min.js                   #   Plotly 本地化
│   ├── app/                            #   前端 ES 模块（13 个文件）
│   │   ├── main.js / api.js / state.js
│   │   ├── constants.js / types.js / utils.js / stats.js
│   │   ├── crossSection.js / crossSectionShap.js
│   │   ├── rollingCohort.js
│   │   ├── lifecycle.js / lifecycleChart.js
│   │   ├── stockModal.js / updateBtn.js
│   │   └── ...
│   └── screenshots/                    #   界面截图
│
├── cls_news/                           # ★ 财联社新闻情感流水线
│   ├── pipeline.py                    #   端到端编排（stock/industry/macro/all）
│   ├── crawler.py                     #   财联社电报爬虫
│   ├── classify.py                    #   规则分类
│   ├── match_*.py                     #   新闻 → 个股/行业/宏观匹配
│   ├── sentiment/                     #   关键词情感判定 + 词典
│   └── merge_outputs.py               #   三流合并输出
│
├── ths_realtime_quotes.py             # iFinD/同花顺实时行情采集
├── ths_merge_quotes_basic.py          # 同花顺 API 底层封装
├── scripts/qmt_style_report.py        # QMT 风格回测报告生成器（viz「策略回测」页数据源）
├── analyze.py / analyze_api.py        # 新闻 LLM 分析（本地 vLLM / 云端 DashScope）
├── cls_news_pipeline_all.py           # 财联社全流程一键启动
│
├── Alpha_old/                         # 旧版 Alpha191 + RL 因子挖掘
├── archive/                           # 归档实验代码（backtest/xgb/rl/...）
├── docs/模块代码对应表.md              # 模块与代码的详细映射文档
├── scripts/                            # 辅助工具
│
├── data/                               # [gitignored] 面板数据、预测输出
├── data_daily/                         # [gitignored] JQ 日线 xlsx
├── alphas/                             # [gitignored] 每因子 CSV 输出
├── factor_cache*/                      # [gitignored] 模型缓存（parquet/权重）
└── logs/                               # [gitignored] 流水线日志
```

---

## 核心流程

生产日更只跑**盘后**（17:00）：`daily_pipeline.sh` 或 `tools/orchestrator.sh`；实盘由 `live_daemon.py` 常驻调度（见下）。

```
【研究链路 · 每交易日 17:05】
数据采集(聚宽) → Alpha191因子 → 缓存更新 → 滚动重训 → predict 内存直算选股
     ↓
【实盘链路 · 次日】
09:25 先卖(到期/跳空止盈) 后买(清单+VOTE2门控+涨停跳过) → 盘中每5分钟止盈巡检
→ 15:10 收盘对账 → QMT(Parallels虚拟机 HTTP:10086, 模拟账户)
```

### 实盘架构

```mermaid
flowchart LR
  subgraph mac [Mac · alpha_craft]
    D[daily_pipeline.sh<br/>盘后拉数+因子+训练] --> P[qmt_trader predict<br/>predict_latest+VOTE2]
    L[live_daemon.py<br/>时钟+锁+重试+急停] --> S[live_pipeline.sh]
    S --> P
    S --> B[qmt_trader buy/sell]
  end
  subgraph vm [Parallels · QMT]
    H[QMT HTTP 服务 :10086]
  end
  B -->|X-Token HTTP| H
  L -.->|data/AUTO_TRADE 急停| S
```

- **分工**：选股/因子/门控全在 Mac；QMT 只做行情快照与下单（只当"手"）。
- **台账**：`data/qmt_buy_list.json`（清单）、`data/qmt_positions.json`（持仓）、`data/qmt_trade_log.json`（逐笔）。
- **锁**：`data/qmt_job_locks/日期_动作.ok`，同一动作当日只跑一次；失败重试 2 次后落 `.fail`。
- **急停**：`echo 0 > data/AUTO_TRADE`（viz 页也可点）；删掉或写 1 恢复。

### 数据流详图

```mermaid
flowchart TD
    subgraph 数据源
        JQ[JoinQuant API]
    end
    subgraph data_daily["data_daily/ 数据采集层"]
        JQ --> xlsx[jq_daily xlsx]
        JQ --> fund[fundamentals csv]
        xlsx --> panel[stock_daily.csv 面板]
        fund --> panel
    end
    subgraph factor_gen["factor_gen/ 因子层"]
        panel --> alpha[run_alphas191_incremental]
        alpha --> cache[factor_cache parquet]
        cache --> rolling[rolling_train 每周重训]
        cache --> predict[factor_predict]
    end
    subgraph 输出
        predict --> csv[predict_linear.csv]
        csv --> viz[viz Web 仪表盘]
        csv --> agent[Cursor agent 分析]
    end
```

---

## 启动脚本

### 命令速查表

| 命令 | 干什么 | 什么时候用 |
|------|--------|-----------|
| `./live_pipeline.sh` | 盘后全流程（拉数→因子→训练→选股清单） | 交易日 17:05（daemon 自动跑） |
| `./live_pipeline.sh buy` | 按昨日清单真实买入（VOTE2/涨停/资金分摊） | 交易日 09:25 后 |
| `./live_pipeline.sh sell` | 卖出巡检（止盈5%/持有2日/T+1守卫） | 开盘/盘中任意时刻 |
| `./live_pipeline.sh status` | 查持仓/委托/资金（只读） | 随时 |
| `./live_pipeline.sh ping` | 测 QMT 连通 | 改网络/重启虚拟机后 |
| `./live_pipeline.sh test_order` | 挂不成交限价单→查委托→自动撤单 | 验证下单链路（无损） |
| `python3 live_daemon.py` | 常驻调度（自动跑上面所有时间窗） | 替代 crontab |
| `python3 live_daemon.py --once open` | 立即手动跑一次「先卖后买」 | 测试 |
| `python3 live_daemon.py --simulate 2026-09-21` | 假时钟彩排当日调度（不下单） | 测试 |
| `python3 live_daemon.py --dry-run` | 只打印将执行的命令 | 测试 |
| `python3 live_daemon.py --status` | 看急停/日历/今日锁 | 排查 |
| `./daily_pipeline.sh` | 纯研究日更（不下单，含情绪+择时） | 只更新研究数据时 |
| `cd viz && python3 server.py` | Web 仪表盘 :8765 | 看报告/viz 操作实盘 |
| `python3 factor_gen/_bt_demo.py` | backtrader 回测（内存直算预测） | 策略验证 |
| `python3 scripts/qmt_style_report.py` | 重新生成 QMT 风格回测报告 | 回测后 |

> 记不住命令就在 viz「实盘控制」页点按钮，等价于跑上面这些命令。

### 1. 实盘常驻 — `live_daemon.py`

```bash
# 推荐：防睡眠常驻（Mac 睡着会错过时间窗）
caffeinate -i python3 live_daemon.py

# 单点测试
python3 live_daemon.py --once open          # 立即先卖后买（真实下单模拟账户）
python3 live_daemon.py --simulate 2026-09-21 # 彩排某天的调度
```

交易日时钟：09:25 `sell→buy`（先 ping）→ 09:40-11:30/13:00-14:50 每5分钟 `sell` → 15:10 `status` → 17:05 `daily`。
安全：当日锁防重、失败重试2次、`data/AUTO_TRADE=0` 急停、QMT ping 不通不下单。
前置：QMT 虚拟机开机且 HTTP 服务在跑；`daily` 需 `JQ_USER/JQ_PASSWORD`。
⚠️ 与 crontab 定时任务二选一；长假前手动开急停（未来工作日无节假日表兜底）。

### 2. 实盘手动 — `live_pipeline.sh`

见上面速查表。等价于 daemon 各时间窗的单步执行，买卖规则：top5、止盈5%、最多持2日、信号日 VOTE2 门控、开盘涨停跳过、递增资金分摊。

### 3. 盘后日更 — `daily_pipeline.sh`

聚宽收盘数据 → 因子 → 预测 → 情绪 → 大盘择时页。周一至周五 17:00。

```bash
export JQ_USER="你的聚宽账号"
export JQ_PASSWORD="你的聚宽密码"

./daily_pipeline.sh
ALPHA_UNIVERSE=csi300 ./daily_pipeline.sh
JQ_LAST_DAYS=10 ./daily_pipeline.sh
```

**步骤**：指数日线 → 基本面 → 行业 → 日线 xlsx → 面板合并 → Alpha191 增量 → 缓存更新(+每周重训) → 预测 → 情绪指标 → 择时报告

**crontab**：`0 17 * * 1-5`

---

### 2. 编排器 — `tools/orchestrator.sh`

crontab 入口：跑 `workflow-postclose`，成功后可选触发 Cursor agent 分析。

```bash
./tools/orchestrator.sh
```

### 3. 财联社新闻流水线 — `cls_news_pipeline_all.py`

```bash
# 全流程（stock + industry + macro）
python3 cls_news_pipeline_all.py

# 单独运行某个 flow
python3 -m cls_news.pipeline --flow stock
python3 -m cls_news.pipeline --flow industry
python3 -m cls_news.pipeline --flow macro
```

---

### 4. Web 仪表盘 — `viz/server.py`

```bash
cd viz

# 开发模式（原生 ESM，支持热刷新）
python3 server.py              # 默认端口 8765
python3 server.py 9000         # 自定义端口

# 生产构建（单文件打包）
npm run build                  # 需 Node.js + esbuild
# 或
python3 build.py               # 纯 Python 打包（无需 Node）

# 生产模式服务
python3 server.py --dist       # 从 dist/ 提供打包后的 bundle.js
```

---

## Web 可视化界面

仪表盘共七个页面，当前顶部股票池切换默认只显示**沪深300**（中证500/1000 已隐藏，改 `viz/app/constants.js` 的 `INDEX_KEYS` 可恢复）。启动后访问 `http://localhost:8765`。

### 页面一：滚动建模筛选

展示滚动训练队列中各因子的 IC 时间序列热力图、当日因子排行榜和队列分布柱状图，用于筛选稳定有效的因子组合。

![滚动建模筛选](viz/screenshots/page_rolling_cohort.png)

### 页面二：因子生命周期监控

对单个因子进行健康度监控：IC 指标卡片、滚动 IC 走势图（含 ±σ 置信带）、健康状态时间轴（健康/衰减/失效）、累计 IC 曲线。可调节滚动窗口和 sigma 阈值。

![因子生命周期](viz/screenshots/page_lifecycle.png)

### 页面三：单日横截面分析

展示某一天的选股结果：模型 Top-5 选股表、SHAP 因子归因分析（解释为何选出这些股票）、因子暴露 Top10/Bottom10、收益分档条形图（五分位单调性检验）。点击股票可弹出 K 线详情。

![单日横截面](viz/screenshots/page_cross_section.png)

### 页面四：因子字典

全量 Alpha191 因子的字典（表达式、含义、IC/IR 统计、数据覆盖），由 `scripts/factor_dictionary.py` 生成，内嵌于 iframe。

### 页面五：大盘择时

情绪指标 → 大盘涨跌的分位研究、三重门控（VOTE2）、回测对比等 ECharts 报告集合，由 `scripts/regen_echarts_report.py` 刷新。

### 页面六：策略回测

`factor_gen/_bt_demo.py` 回测产出的 QMT 深色风格报告（资金曲线/回撤/持仓过程 + 成交明细（含手续费）/持仓区间甘特图/月度热力图/退出分布），由 `scripts/qmt_style_report.py` 渲染，内嵌于 iframe。

### 页面七：实盘控制

在浏览器里操作实盘链路：

- **live_daemon 启动/停止**：后台线程常驻调度，日志实时回显（等价 `python3 live_daemon.py`）
- **live_pipeline 手动执行**：daily / open(先卖后买) / sell / buy / status / ping / test_order 一键按钮，输出实时滚动（等价命令行各子命令）
- **急停开关**：一键开/关 `data/AUTO_TRADE`，急停时 daemon 与手动下单全部拦截

对应后端 API：`/api/live/daemon_start|daemon_stop|daemon_status|pipeline|job_status|kill_switch`。

### API 端点

| 端点 | 用途 |
|------|------|
| `GET /api/factors` | 因子元数据 |
| `GET /api/summary` | 各指数最新日期 |
| `GET /api/ic?index=` | IC 时间序列 |
| `GET /api/cross?index=&date=&factor=` | 横截面五分位 + IC |
| `GET /api/rolling?index=` | 滚动队列权重 |
| `GET /api/model_picks?index=&date=` | 模型选股 |
| `GET /api/shap?index=&date=` | SHAP 归因 |
| `GET /api/stock_kline?index=&code=&days=` | 个股 K 线 |
| `GET /api/update_data?index=` | 触发后台数据更新 |
| `GET /api/update_status` | 更新进度查询 |
| `GET /api/live/daemon_start` / `daemon_stop` / `daemon_status` | live_daemon 启停与状态/日志 |
| `GET /api/live/pipeline?mode=daily\|buy\|sell\|status\|ping\|test_order` | 手动跑一次 live_pipeline |
| `GET /api/live/job_status` | 手动任务进度/输出 |
| `GET /api/live/kill_switch?set=0\|1` | 急停开关（0=停 1=恢复） |

---

## 环境变量与配置

| 变量 | 必需 | 默认值 | 用途 |
|------|------|--------|------|
| `JQ_USER` | 是* | — | 聚宽账号（也可写在 `jq_credentials.local.env`） |
| `JQ_PASSWORD` | 是* | — | 聚宽密码（也可写在 `jq_credentials.local.env`） |
| `THS_REFRESH_TOKEN` | 否 | 内置 | 同花顺 iFinD refresh_token |
| `JQ_LAST_DAYS` | 否 | `5` | 回看交易日数 |
| `ALPHA_UNIVERSE` | 否 | `csi800` | 股票池：csi300/csi500/csi800/csi1000 |
| `REALTIME` | 否 | `0` | `1` = 盘中实时模式 |
| `JQ_START` / `JQ_END` | 否 | — | 显式日期范围 |
| `TRADE_DATE` | 否 | 今日 | 覆盖交易日期 |
| `QMT_BASE_URL` | 否 | `http://10.211.55.5:10086` | QMT HTTP 服务地址（Parallels 虚拟机） |
| `QMT_TOKEN` | 否 | `123456789` | QMT HTTP 的 X-Token |
| `DASHSCOPE_API_KEY` | 否 | — | 云端 LLM 分析（analyze_api.py） |
| `CURSOR_API_KEY` | 否 | — | 链式触发 Cursor agent 分析 |

> **安全提示**：所有凭据已从代码中脱敏。推荐复制 `jq_credentials.local.env.example` → `jq_credentials.local.env` 填写账号（该文件已 gitignore）；也可通过环境变量传入，切勿硬编码或提交入库。

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
export JQ_USER="你的聚宽账号"
export JQ_PASSWORD="你的聚宽密码"

# 3. 首次全量运行（盘后模式，约 10-20 分钟）
./daily_pipeline.sh

# 4. 启动 Web 仪表盘
cd viz && python3 server.py
# 浏览器访问 http://localhost:8765

# 5. 实盘（二选一）
python3 live_daemon.py              # 常驻调度（推荐 caffeinate -i 防睡眠）
# 或 在 viz「实盘控制」页点「启动 daemon」
# 或 继续用 crontab（与 daemon 二选一）：
# cp crontab_daily_pipeline.example /etc/cron.d/alpha-craft
```

### 实盘上手路径（建议顺序）

1. `./live_pipeline.sh ping` — 验证 QMT 连通（Parallels 虚拟机开机 + QMT 客户端登录 + HTTP 服务在跑）
2. `./live_pipeline.sh test_order` — 挂一张不成交的限价单并自动撤，验证下单链路
3. `python3 live_daemon.py --simulate 下一个交易日` — 彩排当日调度
4. 交易日 09:25 手动 `python3 live_daemon.py --once open` — 全真开盘（进模拟账户）
5. 跑顺后 `caffeinate -i python3 live_daemon.py` 常驻，或 viz 页启动；长假前开急停

### Universe 说明

系统支持四个股票池，各自独立的数据路径、因子缓存和预测输出：

| Universe | 指数 | 说明 |
|----------|------|------|
| `csi300` | 沪深300 | 大盘股 |
| `csi500` | 中证500 | 中盘股 |
| `csi800` | 沪深300+中证500 | 大中盘（默认） |
| `csi1000` | 中证1000 | 小盘股 |

### 技术栈

- **数据源**：JoinQuant（聚宽）、iFinD（同花顺）、宽聚分钟线（`/Volumes/Elements/宽聚数据/minute{,2}/`，2017 至 2026-07-03，项目外）
- **因子库**：Alpha191（125 个 + alpha001，生产按缓存列 `--alpha-from-cache`）
- **模型**：滚动线性回归 + 行业中性化
- **实盘**：QMT（Parallels Win 虚拟机 HTTP 外接）+ live_daemon 常驻调度
- **回测**：backtrader（`_bt_demo.py`，与实盘共用 predict 内存直算路径）
- **新闻分析**：财联社电报爬虫 + jieba 分词 + LLM（vLLM/DashScope）
- **前端**：原生 ES Modules + Plotly.js / ECharts
- **后端**：Python `http.server` + REST API
- **编排**：Shell 脚本 + Python CLI + FastMCP Server
- **RL 因子挖掘**：PPO + 遗传算法（Alpha_old/rl_factor_mining/）

