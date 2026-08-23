# Qlib 迁移可行性计划（alpha_craft → 微软 Qlib 框架）

> 状态：**计划稿，远期评估（P5）** · 编写：2026-08-22
> 结论先行：**短期不建议迁移**。当前自研管线已闭环且性能可验证；Qlib 的收益主要在工程标准化与模型生态，但迁移成本高（数据层重构 + 回测口径重建），且滚动训练/生命周期筛选等自研逻辑在 Qlib 中无直接对应物。建议以"局部引入"替代"整体迁移"，详见第四节。

## 一、迁移动机（Qlib 能带来什么）

| 能力 | Qlib 提供 | 现状（alpha_craft） | 增量价值 |
|------|-----------|---------------------|----------|
| 数据层 | 统一二进制格式（qlib dump），自动对齐/复权/停牌处理 | `data/{u}_jq/*.csv` 透视板，手工 ffill | 中——省去手工对齐，但 jq 数据已够干净 |
| 模型生态 | LightGBM/XGB/GRU/Transformer/Alpha158/Alpha360 开箱即用 | 仅 Ridge linear（xgb 计划中） | 高——模型实验效率大幅提升 |
| 回测框架 | `qlib.contrib.backtest`（TopkDropout 等）+ 组合层 | 自研 `portfolio_simulator.py`（台账级） | 中——Qlib 回测粒度不及自研台账（无整手/最低佣金细节） |
| 报告体系 | IC/ICIR/年化/回撤自动报告 | `rolling_train.py` 内嵌 + 手工对照 | 低——已有等价物 |
| 超参搜索 | RDsearch / AutoML 集成 | 无 | 中 |

## 二、迁移成本评估

### 2.1 数据层（成本：高，约 3~5 人日 + 全量历史重导）
- jq CSV → qlib bin 格式需 `dump_bin.py` 重导全历史（2017~2026，125+ 因子 × 3 池）。
- 风险：因子值是**自定义列**（alpha192 等），qlib 表达式引擎不认识，只能当"自定义特征"静态导入，**丢失去噪/中性化等动态计算能力**——这恰是 alpha_craft 的核心资产（`industry_neutralize.py`、滚动 lifecycle 筛选）。

### 2.2 训练层（成本：高，约 5~8 人日）
- 滚动 cohort（逐月、250 日窗、lifecycle 剔除、`model_feature_columns` 对齐）在 Qlib 中需用 `Rolling` workflow 重写，lifecycle 筛选逻辑要外挂自定义 handler。
- 因子池是**动态的**（125 alpha 由 spearman 相关性筛选得出，随窗口滚动变化），Qlib 假设特征集静态，需 hack `DataHandlerLP`。

### 2.3 回测层（成本：中，约 3 人日）
- Qlib TopkDropout 不支持：100 股整手、最低 5 元佣金、停牌顺延卖出、N 仓资金轮转。要么改 Qlib 源码，要么保留自研模拟器只换预测输入——后者可行且推荐。

### 2.4 生产管线（成本：中，约 2~3 人日）
- `daily_pipeline.sh` 全链路（数据同步→因子计算→缓存→滚动训练→预测→viz）需重新对接 qlib workflow runner。

**总成本：约 13~19 人日，且因子动态筛选等核心逻辑迁移后可维护性下降。**

## 三、不做整体迁移的理由

1. **核心资产不可移植**：滚动 lifecycle 因子筛选、行业中性化、动态 `model_feature_columns` 是 alpha_craft 的 alpha 来源之一，Qlib 无对应抽象，强行迁移等于重写。
2. **性能无验证收益**：现有 linear 年化 37.9%（N=2 模拟），没有证据表明 Qlib 框架本身提升收益——提升来自模型（xgb 计划已覆盖）。
3. **运维复杂度**：Qlib 版本迭代快（0.9→0.10 breaking changes 多），生产依赖它反而增加维护面。
4. **数据已闭环**：jq 数据同步 + `factor_cache_update.py` 增量机制稳定运行。

## 四、建议路径：局部引入（按需）

| 阶段 | 动作 | 前置条件 |
|------|------|----------|
| P1（可选，1 人日） | 用 Qlib **Alpha158/Alpha360 因子库**对照现有 125 alpha，找覆盖缺口与增量候选因子（只读它的因子定义，不跑框架） | 无 |
| P2（可选，2 人日） | 用 Qlib 的 **LightGBM/GRU baseline** 在同一份导出数据上做离线 benchmark，验证非线性模型上限，指导 xgb 计划超参 | xgb 升级完成 |
| P3（远期） | 若 P2 显示深度模型显著优于 GBDT（RankIC +30% 以上），再评估数据层全面迁移 | P2 结果 + 人力 |

## 五、决策点

- **本季度**：不迁移，专注 xgb 升级（见 `xgb_upgrade_plan.md`）与因子审计。
- **触发再评估的条件**：① xgb 上线后 RankIC 提升仍 <10%，需要模型族扩展（深度模型）；② 因子池扩展到 300+ 且手工维护成本失控；③ 团队扩容需要标准化工作流。
