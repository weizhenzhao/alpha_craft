# alpha210 入库验证结果（2026-08-21）

## 操作记录

三池均执行：`factor_train_raw` 重建缓存（含 alpha210）→ `rolling_train --all --start 2025-01-01` → `factor_predict`。
回退备份：`factor_cache_{csi300,csi500,csi1000}_bak_20260821_pre_newfactors/`。

| 池 | 缓存列数 | alpha210 列名 | cohorts | 入模率 | 新模型全截面 RankIC (2025+) |
|---|---|---|---|---|---|
| csi300 | 137 | alpha_126 | 80 | 46% | +0.0186 (ICIR 0.135, 正IC天数 59.0%) |
| csi500 | 138 | alpha_127 | 80 | 86% | +0.0203 (ICIR 0.172, 正IC天数 61.6%) |
| csi1000 | 137 | alpha_126 | 79 | 11% | +0.0366 (ICIR 0.279, 正IC天数 71.6%) |

注：csi1000 首次重建时 `--alpha-list` 误写 `alpha.md`（应为 `alpha005`），已用正确清单重跑修复（137 列含 alpha005+alpha210）。

## 新旧对比（脚本 `scripts/compare_rolling_ic_newfactors.py`）

每日用 `cohort_date<=d` 最近 cohort 的线性权重（每日横截面 z-score）预测全截面，与 `future_return` 计算 Spearman RankIC：

| 池 | OLD IC | NEW IC | ΔIC | 提升天数占比 |
|---|---|---|---|---|
| csi300 | +0.0209 | +0.0186 | -0.0023 | 43.9% |
| csi500 | +0.0209 | +0.0203 | -0.0007 | 47.0% |
| csi1000 | 无旧基线 | +0.0366 | — | — |

## csi300 top5 组合回测（关键发现）

| 模型 | 天数 | 累计收益 | 年化夏普 | 日胜率 |
|---|---|---|---|---|
| OLD（126 alpha，0819 基线） | 383 | +76.38% | +1.33 | 52.5% |
| NEW（+alpha210） | 385 | +21.10% | +0.54 | 50.4% |

共同 383 天日均收益差 **-0.00072**。全截面 IC 基本持平，但 top5 头部选股显著变差——因子加入改变了 `rolling_train` 的筛选路径（IC 排序 + 相关性过滤联动），top 端对模型扰动高度敏感。

## 结论与建议

1. **alpha210 单因子 IC 为正**（入库依据成立），入模率 csi500 最高（86%）。
2. **csi300 已回退（2026-08-21 15:47 执行）**：已从 `factor_cache_csi300_bak_20260821_pre_newfactors/` 整目录恢复全部 7 个文件至 `factor_cache_csi300/`。验证：alpha_expressions 136 个（不含 alpha210）、rolling_weights 为 13:05 旧版（80 cohorts，最新 2026-08-20）、parquet 931M 旧版。带 alpha210 的新版留档于 `factor_cache_csi300_bak_20260821_with210/`。回退后已用旧缓存重新生成 `data/predict/predict_csi300_linear.csv`（385 天，累计 +56.34%，夏普 +1.05，与 0819 基线 383 天逐日收益差为 0，口径完全恢复）。
3. **csi500 可保留观察**：IC 差异微小（-0.0007），入模率高但无收益优势；若保守可同样回退。
4. **csi1000 可保留**：新模型 IC 绝对值三池最高（+0.0366, ICIR 0.279, 正 IC 天数 71.6%），且 alpha210 入模率仅 11%，模型主体未受扰动。
5. 后续若重新入库单因子，建议同时跑 top-N 组合对比（全截面 IC 不足以反映头部选股质量）。