# rolling_train 相关性过滤 Pearson → Spearman 实验记录（2026-08-21）

## 改动内容

`factor_gen/rolling_train.py` 中因子去冗余的相关性口径由日均横截面 Pearson 改为 Spearman：

- `mean_daily_pearson` → `mean_daily_spearman`，`corr(method="pearson")` → `corr(method="spearman")`
- 文件头 / `filter_by_correlation` 文档 / `--max-corr` 帮助文本同步更新（默认阈值 0.6 不变）
- `run_research_factor_lab.py` 中的函数名引用同步更新
- 动机：IC 筛选用的是 RankIC（秩口径），去冗余却用 Pearson（线性口径），两者不一致；Spearman 对单调变换稳健，与 IC 口径对齐

## 冒烟验证

构造单调非线性因子对（x 与 e^x）：Spearman=1.0 正确识别为完全冗余并剔除（旧 Pearson 口径会漏掉，Pearson<1）。

## csi300 全量重训对比（125+辅助特征池，train_win=250, 80 cohorts）

| 口径 | 天数 | 日均RankIC(预测分数) | top5累计 | Sharpe | 最大回撤 | 胜率 |
|---|---|---|---|---|---|---|
| Pearson 基线（predict_csi300_linear_baseline126_20260819.csv） | 383 | -0.0183 | **+76.38%** | +1.33 | -20.77% | 52% |
| Spearman（本次重训） | 385 | **+0.0346** | +42.10% | +0.86 | -20.55% | 49% |

重叠 383 天分年：

| 年份 | Pearson | Spearman |
|---|---|---|
| 2025 | +52.76% | +35.00% |
| 2026 至今 | +15.46% | **+18.75%** |

## 结论

- Spearman 版预测分数与次日收益的整体秩相关更正（+0.0346 vs -0.0183），排序方向更稳健，2026 年（近端）占优。
- 但 2025 年 top5 组合明显落后（-17.8pp），总体回测收益 Pearson 基线更强；Pearson 版"IC 为负但 top5 赚钱"说明其收益更多来自头部极端因子暴露，风格上更激进。
- **生产建议**：保守起见生产可继续用 Pearson 基线；Spearman 作为备选口径保留在代码中（重训时自动生效，回退只需恢复备份权重并还原代码）。

## 回退方法（如需恢复 Pearson 生产）

```bash
# 1) 恢复 Pearson 版权重（126 因子池基线）
cp factor_cache_csi300_bak_20260819_clean126/rolling_weights.json factor_cache_csi300/rolling_weights.json
# 2) 还原代码
git checkout factor_gen/rolling_train.py factor_gen/run_research_factor_lab.py
# 3) 重新生成预测
python3 factor_gen/factor_predict.py --top 5 --start-date 2025-01-01 --end-date 2026-12-31 \
  --vol-lambda 0 --future-days 1 --out data/predict/predict_csi300_linear.csv --universe csi300
```

## 注意

- csi500 / csi1000 池的 `rolling_weights.json` 未重训，仍为 Pearson 版（本次改动不影响其生产行为）；如需切换需各自执行 `rolling_train.py --all`。
- Spearman 版当前生产文件：`factor_cache_csi300/rolling_weights.json`（80 cohorts，2026-08-21 生成）。
- 生产预测输出：`data/predict/predict_csi300_linear.csv`（`factor_predict.py` 固定写入 `data/predict/` 目录）。
