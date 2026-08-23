# Alpha Craft — A 股量化选股系统

Alpha Craft 是一套面向 A 股市场的**量化选股流水线**，覆盖从数据采集、因子计算、模型训练、每日预测到可视化分析的全链路。系统以 Alpha191 因子库为基础，结合滚动线性回归、市场状态识别（regime）与新闻情感分析，生成每日 Top-N 选股清单，并通过 Web 仪表盘进行可视化复盘。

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
├── daily_pipeline.sh                  # 主流水线：盘后 8 步 / 盘中 4 步
├── postclose_pipeline.sh              # 盘后 JQ 数据覆盖（修正盘中 THS 快照）
├── realtime_pipeline.sh               # 盘中数据采集（THS 实时 + JQ 基本面）
├── realtime_alpha_predict_pipeline.sh # 盘中全链路：数据 → 因子 → 预测
├── crontab_daily_pipeline.example     # crontab 示例
├── requirements.txt                    # Python 依赖
│
├── factor_gen/                         # ★ 核心：因子计算 / 训练 / 预测 / regime
│   ├── factor_calculate.py             #   Alpha 表达式计算引擎
│   ├── factor_train_raw.py             #   全量因子缓存构建（中性化 → Z-score → 线性回归）
│   ├── factor_predict.py               #   加载权重 → 预测次日收益 → Top-N 选股
│   ├── factor_cache_update.py          #   增量更新 parquet 缓存（不重训）
│   ├── rolling_train.py                #   滚动重训（5 天节奏，250 天窗口）
│   ├── run_alphas191.py                #   Alpha191 全量批量计算（多进程）
│   ├── run_alphas191_incremental.py   #   Alpha191 增量计算（仅最新交易日）
│   ├── alphas_func.py                  #   Alpha191 数学原语（Log/Delta/Corr/Rank…）
│   ├── industry_neutralize.py          #   行业 + log(市值) 中性化
│   ├── regime_detector.py              #   规则法 regime 识别（牛/震荡/熊）
│   ├── regime_backtest.py              #   regime 感知参数回测框架
│   ├── regime_grid_search.py           #   regime 窗口×阈值网格搜索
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

整个系统按交易日分为**盘中实时**和**盘后补全**两条主线：

```
数据采集 → 因子计算 → 缓存更新 → 预测选股 → 可视化/分析
JQ + THS    Alpha191    parquet     线性模型    Web + LLM
```

### 盘中实时流程（14:45 触发）

```
THS 实时快照 → JQ 基本面 → 面板合并 → Alpha191 增量 → 缓存更新 → 预测选股
```

1. **THS 实时行情**：`ths_realtime_quotes.py` 抓取成分股快照
2. **JQ 基本面**：`jq_stock_fundamentals.py` 补充最新基本面
3. **面板合并**：`jq_stock_daily.py` 合并行情 + 基本面
4. **Alpha191 增量**：`run_alphas191_incremental.py` 仅计算最新交易日
5. **缓存更新**：`factor_cache_update.py` 增量更新 parquet
6. **预测**：`factor_predict.py` → Top-5 选股 → `predict_linear.csv`

### 盘后补全流程（17:00 触发）

```
JQ 权威收盘数据覆盖 → 指数日线 → 基本面 → 面板合并 → Alpha191 增量 → 缓存更新 → 滚动重训(每周) → 预测
```

盘后用 JoinQuant 权威收盘数据**覆盖**盘中 THS 快照，然后重跑因子与预测。每周触发一次滚动重训（`rolling_train.py`，5 天节奏、250 天窗口、生命周期健康过滤）。

### 数据流详图

```mermaid
flowchart TD
    subgraph 数据源
        JQ[JoinQuant API]
        THS[iFinD/同花顺 实时]
    end
    subgraph data_daily["data_daily/ 数据采集层"]
        JQ --> xlsx[jq_daily xlsx]
        JQ --> fund[fundamentals csv]
        THS --> xlsx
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

### 1. 盘中实时预测 — `realtime_alpha_predict_pipeline.sh`

盘中全链路：THS 快照 → 因子 → 预测，适合 14:45 运行。

```bash
# 设置环境变量（必须）
export JQ_USER="你的聚宽账号"
export JQ_PASSWORD="你的聚宽密码"
export THS_REFRESH_TOKEN="你的同花顺 refresh_token"  # 可选

# 运行（默认 universe=csi800）
./realtime_alpha_predict_pipeline.sh

# 指定 universe
ALPHA_UNIVERSE=csi300 ./realtime_alpha_predict_pipeline.sh
```

**6 个步骤**：THS 快照 → JQ 基本面 → 面板合并 → Alpha191 增量 → 缓存更新 → 预测

**建议 crontab**：`45 14 * * 1-5`

---

### 2. 盘后数据补全 — `postclose_pipeline.sh`

用 JQ 权威收盘数据覆盖盘中 THS 快照。

```bash
export JQ_USER="你的聚宽账号"
export JQ_PASSWORD="你的聚宽密码"

# 仅补今天
./postclose_pipeline.sh

# 补最近 5 个交易日
JQ_LAST_DAYS=5 ./postclose_pipeline.sh

# 指定日期范围
JQ_START=2026-08-01 JQ_END=2026-08-10 ./postclose_pipeline.sh
```

**4 个步骤**：JQ 日线覆盖 → 指数日线 → 基本面 → 面板合并

---

### 3. 主流水线 — `daily_pipeline.sh`

最完整的端到端流水线，支持盘后 8 步和盘中 4 步两种模式。

```bash
export JQ_USER="你的聚宽账号"
export JQ_PASSWORD="你的聚宽密码"

# 盘后模式（默认，8 步）
./daily_pipeline.sh

# 盘中实时模式（4 步）
REALTIME=1 ./daily_pipeline.sh

# 指定 universe 和回看天数
ALPHA_UNIVERSE=csi500 JQ_LAST_DAYS=10 ./daily_pipeline.sh
```

**盘后 8 步**：指数日线 → 基本面 → 行业 → 日线 xlsx → 面板合并 → Alpha191 增量 → 缓存更新(+每周重训) → 预测

**盘中 4 步**：JQ 实时 → Alpha191 增量 → 缓存更新 → 预测

**建议 crontab**：`0 17 * * 1-5`

---

### 4. 盘中数据采集 — `realtime_pipeline.sh`

仅采集盘中数据（不含预测），适合 14:50 运行。

```bash
export JQ_USER="你的聚宽账号"
export JQ_PASSWORD="你的聚宽密码"
export THS_REFRESH_TOKEN="你的同花顺 refresh_token"  # 可选

./realtime_pipeline.sh
# 指定交易日期
TRADE_DATE=2026-08-15 ./realtime_pipeline.sh
```

**3 个步骤**：THS 快照 → JQ 基本面 → 面板合并

> 运行后需在收盘后执行 `postclose_pipeline.sh` 恢复数据一致性。

---

### 5. 编排器 — `tools/orchestrator.sh`

MCP 感知的 crontab 入口，支持 workflow + 可选的预测后分析。

```bash
# 盘中 workflow
./tools/orchestrator.sh realtime

# 盘后 workflow + 触发 Cursor agent 分析
./tools/orchestrator.sh postclose
```

---

### 6. 财联社新闻流水线 — `cls_news_pipeline_all.py`

```bash
# 全流程（stock + industry + macro）
python3 cls_news_pipeline_all.py

# 单独运行某个 flow
python3 -m cls_news.pipeline --flow stock
python3 -m cls_news.pipeline --flow industry
python3 -m cls_news.pipeline --flow macro
```

---

### 7. Web 仪表盘 — `viz/server.py`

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

仪表盘共三个页面，支持 csi300 / csi500 / csi1000 三个股票池切换。启动后访问 `http://localhost:8765`。

### 页面一：滚动建模筛选

展示滚动训练队列中各因子的 IC 时间序列热力图、当日因子排行榜和队列分布柱状图，用于筛选稳定有效的因子组合。

![滚动建模筛选](viz/screenshots/page_rolling_cohort.png)

### 页面二：因子生命周期监控

对单个因子进行健康度监控：IC 指标卡片、滚动 IC 走势图（含 ±σ 置信带）、健康状态时间轴（健康/衰减/失效）、累计 IC 曲线。可调节滚动窗口和 sigma 阈值。

![因子生命周期](viz/screenshots/page_lifecycle.png)

### 页面三：单日横截面分析

展示某一天的选股结果：模型 Top-5 选股表、SHAP 因子归因分析（解释为何选出这些股票）、因子暴露 Top10/Bottom10、收益分档条形图（五分位单调性检验）。点击股票可弹出 K 线详情。

![单日横截面](viz/screenshots/page_cross_section.png)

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

# 5. 设置 crontab 自动运行
cp crontab_daily_pipeline.example /etc/cron.d/alpha-craft
# 按需编辑时间与路径
```

### Universe 说明

系统支持四个股票池，各自独立的数据路径、因子缓存和预测输出：

| Universe | 指数 | 说明 |
|----------|------|------|
| `csi300` | 沪深300 | 大盘股 |
| `csi500` | 中证500 | 中盘股 |
| `csi800` | 沪深300+中证500 | 大中盘（默认） |
| `csi1000` | 中证1000 | 小盘股 |

### 技术栈

- **数据源**：JoinQuant（聚宽）、iFinD（同花顺）
- **因子库**：Alpha191（125 个因子）
- **模型**：滚动线性回归 + 行业中性化 + 市场状态门控
- **新闻分析**：财联社电报爬虫 + jieba 分词 + LLM（vLLM/DashScope）
- **前端**：原生 ES Modules + Plotly.js
- **后端**：Python `http.server` + REST API
- **编排**：Shell 脚本 + Python CLI + FastMCP Server
- **RL 因子挖掘**：PPO + 遗传算法（Alpha_old/rl_factor_mining/）

