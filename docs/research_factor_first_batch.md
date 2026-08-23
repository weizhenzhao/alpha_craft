# 第一批研报因子实验

本实验只新增研究代码，不修改生产因子缓存、线性权重、滚动权重或每日预测链路。

## 因子定义

| 因子 | 口径 | 主要假设 |
|---|---|---|
| `apb_5d_mean20` | 每日先算 5 日 `log(等权价格 / 量加权价格)`，再取 20 日均值。 | 低价日放量视为买压，高价日放量视为卖压。 |
| `low_amp_mom_160` | 过去 160 日按日振幅排序，汇总低振幅 70% 交易日的收益。 | 低振幅日更像信息消化，高振幅日更多情绪与反转。 |
| `resid_mom_120` | 个股收益对指数收益滚动 120 日回归，汇总残差收益。 | 剥离大盘与 Beta 后的个股趋势更干净。 |
| `pure_ivol_20` | 20 日残差收益波动率取负，并用滞后一期因子做截面正交。 | A 股存在低波溢价；剔除延续项后观察新增信息。 |
| `cgo_250` | 250 日内用换手率衰减权重估计平均成本，`(现价-成本)/现价`。 | 持有人浮盈/浮亏状态影响风险偏好。 |

APB 默认用 `(high+low+close)/3` 作为价格基准，而不是数据表里的 `均价(元)`。原因是历史数据中 `均价(元)` 与复权后的 OHLC 存在口径不一致，早期大量样本不在 `[low, high]` 区间内。可以用 `--vwap-source provided` 做对照，但结果要谨慎解释。

## 运行

```bash
ALPHA_UNIVERSE=csi300 python3 factor_gen/run_research_factor_lab.py --universe csi300
```

可选参数：

```bash
python3 factor_gen/run_research_factor_lab.py \
  --universe csi500 \
  --start-date 2025-01-01 \
  --vwap-source typical \
  --quantiles 10
```

首次验证可先限制股票数量。抽样会保留每只股票的全历史，只在评估窗口内挑选有行情的股票，因此不破坏 120/250 日回看窗口：

```bash
ALPHA_UNIVERSE=csi300 python3 factor_gen/run_research_factor_lab.py \
  --universe csi300 \
  --start-date 2026-07-01 \
  --end-date 2026-08-01 \
  --sample-stocks 40 \
  --quantiles 5
```

## 输出

输出目录为 `data/research_factor_lab/<universe>/`：

- `factor_values.parquet`：全历史因子值与 1/3/5 日未来收益。
- `factor_metrics.csv`：RankIC、ICIR、IC 胜率、分组收益和多空收益。
- `factor_quantile_returns.csv`：逐日分组明细。
- `factor_correlation.csv`：5 个新因子之间的相关性。
- `existing_factor_correlation.csv`：新因子与现有 Alpha191 缓存因子的相关性。
- `run_meta.json` 与 `report.md`：实验配置、数据审计和摘要。

## 判断标准

一个因子进入下一阶段前，至少应满足：

1. 1/3/5 日中至少一个持有期 ICIR 方向稳定，IC 胜率不低于 55%。
2. 分组收益不完全来自极端组，Top 组多头有可用性。
3. 与现有因子最大 Spearman 相关性绝对值低于 0.7，理想值低于 0.6。
4. 2025 年以来样本不明显失效。
5. 剔除 ST、涨跌停和停牌跨期后仍有效。

## 跨 universe 结果

三个 universe 均已完成行业 + log 市值中性化实验，评估窗口为 2025-01-01 至 2026-08-17，共 383 个交易日。下表按各因子表现最好的持有期汇总：

| 因子 | universe | 最好持有期 | RankIC | ICIR | IC 胜率 | 10 分组多空 | 与现有 Alpha 最大相关性 | 初判 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `apb_5d_mean20` | csi300 | 5d | 0.0373 | 0.408 | 65.0% | 0.00308 | -0.457 | 通过复验 |
| `apb_5d_mean20` | csi500 | 5d | 0.0374 | 0.428 | 66.1% | 0.00212 | -0.463 | 通过复验 |
| `apb_5d_mean20` | csi1000 | 5d | 0.0487 | 0.636 | 73.9% | 0.00328 | -0.474 | 通过复验 |
| `low_amp_mom_160` | csi300 | 5d | 0.0192 | 0.204 | 58.0% | 0.00148 | -0.238 | 方向合格，跨盘失效 |
| `pure_ivol_20` | csi300 | 5d | 0.0120 | 0.147 | 57.4% | 0.00122 | 0.304 | 方向合格，强度偏弱 |
| `resid_mom_120` | csi300 | 1d | -0.0160 | -0.166 | 42.6% | -0.00074 | 0.487 | 当前口径不通过 |
| `cgo_250` | csi300 | 5d | -0.0131 | -0.112 | 45.7% | 0.00226 | 0.682 | 相关性贴近红线且方向弱，不通过 |

`low_amp_mom_160` 在 csi500/csi1000 中 IC 虽为正，但 5 日多空为负；`resid_mom_120` 和 `cgo_250` 在小盘 universe 中方向继续走弱。第一批只推进 APB。

## APB 三项复验

### 1. 分年度稳定性

复验窗口为 2015-01-01 至 2026-08-17，价格基准为 `typical`。三个 universe、12 个年度的 APB 5 日 RankIC 全部为正。

| universe | 平均 RankIC | 平均 ICIR | 平均 IC 胜率 | 负 IC 年度 |
|---|---:|---:|---:|---:|
| csi300 | 0.0307 | 0.3215 | 61.4% | 0 |
| csi500 | 0.0288 | 0.3259 | 62.0% | 0 |
| csi1000 | 0.0437 | 0.5741 | 72.6% | 0 |

### 2. 价格基准敏感性

| universe | typical RankIC | provided RankIC | close RankIC | 结论 |
|---|---:|---:|---:|---|
| csi300 | 0.0307 | 0.0299 | 0.0310 | 方向稳定 |
| csi500 | 0.0288 | 0.0277 | 0.0304 | 方向稳定 |
| csi1000 | 0.0437 | 0.0438 | 0.0453 | 方向稳定 |

生产继续使用 `(high+low+close)/3`。数据源 `均价(元)` 与复权 OHLC 口径不一致：落在当日 `[low, high]` 内的比例仅 csi300 14.93%、csi500 24.24%、csi1000 33.79%。

### 3. 多头组收益来源

Top 10% 相对全样本等权的 5 日超额，价格基准为 `typical`：

| universe | 平均 5 日超额 | 行业配置 | 行业内选股 | 市值配置 | 市值内选股 | 平均 Top 只数 |
|---|---:|---:|---:|---:|---:|---:|
| csi300 | 0.000515 | 0.000016 | 0.000499 | 0.000003 | 0.000479 | 27.83 |
| csi500 | 0.000741 | -0.000055 | 0.000796 | 0.000066 | 0.000671 | 43.79 |
| csi1000 | 0.000627 | -0.000388 | 0.001014 | -0.000153 | 0.000832 | 83.38 |

全周期看，收益主要来自行业内选股，而不是押中行业或市值暴露。但 Top 组年度超额并非每年为正：

| universe | 年度超额为负的年份 |
|---|---|
| csi300 | 2016、2019、2021 |
| csi500 | 2022、2024 |
| csi1000 | 2016、2017、2025、2026 |

## 最终判定

`apb_5d_mean20` 作为模型排序特征有条件通过：

1. 三个 universe、12 个年度 RankIC 全部为正；
2. typical/provided/close 三种价格基准不改变方向；
3. 与现有 Alpha191 因子的最大相关性绝对值均低于 0.5；
4. 多头组全周期超额为正，且主要来自行业内选股。

它不适合直接作为 Top 10% 单因子多头策略，因为三个 universe 都存在年度超额为负的年份。因此生产接入定位是“影子缓存 + 重训模型特征”，不是单独轮动信号，也不是直接替换现有权重。

详细生产方案见 `docs/apb_production_integration_plan.md`。

## 复验输出

- `data/research_factor_lab/<universe>/apb_validation/yearly_metrics.csv`
- `data/research_factor_lab/<universe>/apb_validation/top_group_daily.csv`
- `data/research_factor_lab/<universe>/apb_validation/top_group_summary.csv`
- `data/research_factor_lab/<universe>/apb_validation/report.md`
- `data/research_factor_lab/<universe>/apb_validation/run_meta.json`

其中 `<universe>` 可为 `csi300`、`csi500`、`csi1000`。

## 生产接入前置条件

APB 不能直接把滚动计算塞进当前单日增量特征工程。需要按“目标日 + 前 60 个交易日回看，计算完整序列，只输出目标日”的模式改造训练与增量链路；具体方案见 `docs/apb_production_integration_plan.md`。
