# 第二批研报因子实验

本实验只新增独立研究代码，不修改生产因子缓存、模型权重、滚动训练或每日预测链路。

## 因子口径

| 因子族 | 口径 | 初判 |
|---|---|---|
| `str_salience_20` | `sigma=abs(r_i-r_m)/(abs(r_i)+abs(r_m)+0.1)`；每日按 sigma 降序排名，权重 `0.7^rank/mean(0.7^rank)`；与个股收益做 20 日协方差。 | raw 有信息，行业 + 市值中性化后独立强度不足。 |
| `amp_high/low/ideal_20_lam*` | 日振幅 `high/low-1`；当日 close 在过去 20 个有效交易日的滚动分位定义高低价格状态；`ideal=高价态平均振幅-低价态平均振幅`。 | 中性化后方向稳定，是第二批主要候选。 |
| `market_vol/market_turnover/vt_kernel/vol_turn_heat` | 市场换手 `sum(amount)/sum(market_cap)`，250 日均值；市场波动为 250 日年化收益标准差；z-score 仅使用 T-1 前历史。 | 与现有市场状态向量重合度高，暂不直接新增。 |

`lambda` 沿用原始 notebook 的 rank 阈值，而不是尾部比例：`lam6` 表示 `rank>=60%`，即约 40% 交易日处于高价态。

## 数据处理

- 价格结构、振幅和未来收益均使用同一张前复权行情表，避免复权基准混用。
- 提供商 `涨跌幅(%)` 与 `换手率(%)` 固定除以 100，不再用中位数启发式判断。
- 涨跌停阈值：主板 10%；科创板 20%；北交所 30%；创业板 2020-08-24 起 20%、之前 10%。识别使用提供商涨跌幅，容差 0.1%。
- 停牌定义为成交量为空或非正、换手率为空或非正；市场日历缺行按不可用观察处理。
- T 日信号剔除停牌、涨停、跌停；T+h 未来收益要求 T+1 至 T+h 路径连续可交易，任何停牌或缺行置 NaN。
- 振幅价格状态剔除停牌与一字涨跌停，并沿用原始实现的“事件后一日剔除”规则，避免 suspension gap 后第一日污染状态分位。

## 运行

完整中性化实验使用带 `scikit-learn` 的 Python 3.9 环境：

```bash
env PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.9 \
  factor_gen/run_research_factor_lab_batch2.py \
  --universe csi1000 \
  --start-date 2015-01-01 \
  --output-root /private/tmp/research_factor_lab_batch2_neutralized
```

年度稳定性诊断：

```bash
env PYTHONDONTWRITEBYTECODE=1 \
  /Users/zhaoweizhen/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  factor_gen/analyze_research_factor_batch2.py \
  /private/tmp/research_factor_lab_batch2_neutralized/csi1000/factor_values.csv \
  --start-date 2015-01-01 \
  --min-obs 30 \
  --output /private/tmp/research_factor_lab_batch2_neutralized/csi1000/yearly_stability.csv
```

## 中性化后结果

评估窗口为 2015-01-01 至 2026-08-18，使用行业哑变量加 log 市值联合中性化，持有期为 5 日：

| 因子 | universe | RankIC | RankICIR | IC 胜率 | Q1-Q10 | 单调性 |
|---|---|---:|---:|---:|---:|---:|
| `amp_ideal_20_lam4` | csi300 | -0.0252 | -0.3107 | 38.4% | -0.00254 | -0.915 |
| `amp_ideal_20_lam6` | csi300 | -0.0246 | -0.3076 | 38.1% | -0.00204 | -0.600 |
| `str_salience_20` | csi300 | -0.0111 | -0.1165 | 44.2% | -0.00102 | -0.576 |
| `amp_ideal_20_lam4` | csi500 | -0.0344 | -0.4565 | 30.9% | -0.00357 | -0.976 |
| `amp_ideal_20_lam6` | csi500 | -0.0373 | -0.5152 | 29.4% | -0.00378 | -0.855 |
| `str_salience_20` | csi500 | -0.0152 | -0.1774 | 42.4% | -0.00182 | -0.891 |
| `amp_ideal_20_lam4` | csi1000 | -0.0501 | -0.5932 | 25.8% | -0.00553 | -0.952 |
| `amp_ideal_20_lam6` | csi1000 | -0.0551 | -0.6535 | 23.8% | -0.00638 | -0.976 |
| `str_salience_20` | csi1000 | -0.0062 | -0.0569 | 49.0% | -0.00197 | 0.212 |

负 IC 表示因子值越高、未来收益越低；若作为排序特征，方向取负即可。1/3/5 日网格中，5 日通常是强于 3 日的持有期，1 日较弱；本实验未测试 10 日，不能外推“5 日全局最优”。

## 年度稳定性

neutralized 版本中，`amp_ideal_20_lam4` 与 `amp_ideal_20_lam6` 在三个 universe、12 个年度的 RankIC 全部为负。`str_salience_20` 在 csi300/csi500/csi1000 的负 IC 年度分别为 8/11/6 年，方向不稳定。

两个 ideal 振幅变体的中性化后相关性为 0.72-0.775，不需要同时进入模型。建议以 `amp_ideal_20_lam6` 为主候选，`lam4` 作为阈值敏感性对照。

STR 与 ideal 振幅的秩相关性只有约 0.12-0.20，但中性化后预测强度明显衰减，说明它的 raw 信息可能主要来自行业、市值或波动暴露，而不是独立排序信息。

## Regime 结果

20 日指数收益的时间序列 RankIC：

| universe | market_vol_250 | vt_kernel_250 | vol_turn_heat_250 |
|---|---:|---:|---:|
| csi300 | 0.131 | 0.138 | -0.009 |
| csi500 | 0.171 | 0.100 | 0.131 |
| csi1000 | 0.174 | 0.095 | 0.147 |

分组上有一定“高波后修复”现象。例如 csi1000 的 20 日平均收益：高波低换 2.95%、高波高换 2.25%、低波高换 -0.69%、低波低换 0.23%。但 `vol_turn_heat_250` 与现有 `vol_mean_60` 的 Spearman 相关在三个 universe 分别为 0.784、0.748、0.718，重合度偏高。

因此不建议把 regime 特征作为新增市场状态向量直接入库。更合理的下一轮验证是：只测试四象限或高波状态与 `amp_ideal_20_lam6`、APB 的交互项是否带来增量。

## 数据审计

| universe | rows | stocks | 涨停/跌停/一字 | 换手缺失率 | 5日未来收益有效率 |
|---|---:|---:|---|---:|---:|
| csi300 | 891,186 | 700 | 6,538 / 4,111 / 758 | 1.94% | 97.25% |
| csi500 | 1,487,300 | 1,414 | 15,880 / 10,186 / 2,114 | 2.63% | 96.33% |
| csi1000 | 2,891,190 | 2,840 | 41,567 / 26,437 / 6,589 | 3.47% | 95.28% |

提供商涨跌幅与 `close/pre_close-1` 的中位数绝对误差在三个 universe 均为机器精度量级，百分比口径修复有效。

## 判定

`amp_ideal_20_lam6` 有条件进入下一轮影子复验：

1. 三个 universe、12 个年度 neutralized RankIC 全为负；
2. 5 日方向和分组单调性稳定，且在 csi500/csi1000 中强度更高；
3. 行业 + log 市值中性化没有消除信号；
4. 与 STR 的相关性低，但与现有 Alpha191 因子的相关性尚未完成。

下一步应补齐四项后再考虑生产接入：

1. 在具备 `pyarrow` 的环境中计算与现有 Alpha191 缓存的最大相关性；
2. 做 Top 10% 多头收益来源拆分和交易成本压力测试；
3. 测试 `lam4/lam6`、20/40 日窗口及高低价格状态替代定义的敏感性；
4. 与 APB 组合做增量边际贡献测试，并测试高波 regime 交互项。

STR 不作为独立排序因子推进。regime 特征不直接入库，只保留为交互项候选。

## 生产影子接入

`amp_ideal_20_lam6` 曾按 APB 的影子模式接入代码：`factor_gen/amp_alpha.py` 负责全历史与目标日因果计算，`factor_train_raw.py --apb --amp` 可把它追加到 APB 之后参与重训。该列保持实验口径：行业 + log 市值中性化、不做 MAD；原始方向不改，由线性模型学习负向系数。此接入不改变既有模型权重和预测产物，必须显式重训后才生效。（注：alpha209 两轮实测拖累已移除，表层入口 `run_amp_alpha.py` 已在 2026-08-21 目录清理中删除，`amp_alpha.py` 因被 `factor_cache_update.py`/`factor_train_raw.py` 硬 import 保留。）

## 输出

小体积汇总文件同步在 `data/research_factor_lab_batch2/<universe>/`：

- `report.md`
- `factor_metrics.csv`
- `factor_correlation.csv`
- `regime_metrics.csv`
- `regime_group_returns.csv`
- `regime_existing_correlation.csv`
- `yearly_stability.csv`
- `run_meta.json`

完整 `factor_values.csv` 与逐股分组明细保留在 `/private/tmp/research_factor_lab_batch2_neutralized/<universe>/`，未写入外部项目，避免生成约数 GB 的中间产物。

## 相关性口径修正（2026-08-21）

`existing_factor_correlations` 已从 pooled（全样本混合排名）改为**逐日横截面 Spearman**：每个交易日内对成对完整样本排名后取相关，再对交易日聚合输出 `daily_spearman_mean/std/abs_p95/abs_max`。与生产 `rolling_train.mean_daily_pearson` 的"按日算再平均"口径一致，避免把因子跨日水平漂移混进冗余判断；旧 pooled 值保留为 `pooled_spearman_corr` 审计对照列。batch1 与 batch2 现共用同一实现（batch2 本地副本已删除）。`std` 大说明该因子对的冗余性随 regime 漂移，应结合 `abs_p95` 一起看。
