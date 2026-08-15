# 强化学习因子挖掘 (RL Factor Mining)

基于强化学习的自动化因子挖掘系统，使用 **PPO (Proximal Policy Optimization)** 算法和遗传算法来发现高 IC 的量化因子。

## 核心特点

- **PPO 算法**：样本复用、稳定训练、裁剪目标防止策略崩溃
- **GAE 优势估计**：更稳定的梯度信号
- **双网络架构**：策略网络 + 价值网络
- **经验回放**：每个样本可更新 4 次（默认）

## 支持的数学运算

参考 `Alpha_old/alphas191.py` 中的函数：

- **时序运算**: `sum`, `mean`, `std`, `tsmax`, `tsmin`, `tsrank`, `delta`, `delay`, `corr`, `cov`
- **截面运算**: `rank`
- **二元运算**: `add`, `sub`, `mul`, `div`, `max`, `min`
- **数学函数**: `abs`, `sign`, `log`

## 原始数据字段

- `open`, `high`, `low`, `close`, `volume`, `vwap`, `amount`, `returns`

## 使用方法

### 1. PPO 完整训练（使用 2014-2026 全部数据 + 并行加速）

```bash
# 完整训练（对齐 AlphaCFG run_pool：外层 iteration × NUM × num_games 局 / 轮）
# 默认：50 iterations，每轮 2×50=100 局，replay 上限 20000，PPO batch 64
python -m Alpha_old.rl_factor_mining.train --method ppo

# 保存结果到指定目录
python -m Alpha_old.rl_factor_mining.train --method ppo --save-dir ./rl_results

# 与官方脚本类似：NUM=2, num_games=50, batch 64（可显式写出）
python -m Alpha_old.rl_factor_mining.train --method ppo \
  --num-iterations 50 --num-collection-passes 2 --num-games 50 --batch-size 64 --replay-buffer-size 20000

# 兼容旧参数：--episodes 会当作 --num-iterations
python -m Alpha_old.rl_factor_mining.train --method ppo --episodes 300

# 调整并行进程数（建议等于 max-steps）
python -m Alpha_old.rl_factor_mining.train --method ppo --max-steps 20 --n-workers 20
```

**默认行为**：
- 使用 `2014-06-16` 至 `2026-03-16` 共 **2856 天** 数据计算 IC
- **并行加速**：每个 episode 的 15 个表达式同时计算（15 进程）
- **加速效果**：15 进程 ≈ 10-12 倍加速（vs 串行）

### 2. 快速测试模式（调试用）

```bash
# 只使用最近 100 天数据，快速验证代码
python -m Alpha_old.rl_factor_mining.train --method ppo --quick-test --num-iterations 5

# 禁用并行（串行模式，用于调试）
python -m Alpha_old.rl_factor_mining.train --method ppo --quick-test --no-parallel --num-iterations 2
```

### 3. REINFORCE 基线（对比）

```bash
# 完整训练（默认 50 iterations；更长可加 --num-iterations 200）
python -m Alpha_old.rl_factor_mining.train --method ppo

# 快速测试
python -m Alpha_old.rl_factor_mining.train --method ppo --quick-test --num-iterations 5
```

### 4. 遗传算法训练

```bash
# 完整训练

# 快速测试
```

### 5. 同时运行所有方法对比

```bash
# 全部使用完整数据
python -m Alpha_old.rl_factor_mining.train --method all --episodes 500 --generations 100

# 全部快速测试
python -m Alpha_old.rl_factor_mining.train --method all --quick-test
```

### 6. 快速测试系统

```bash
python -m Alpha_old.rl_factor_mining.run_quick_test
```

## 并行加速说明

### 原理
```
传统串行模式（慢）:
Episode 1: 生成 expr1 → 计算 IC → 生成 expr2 → 计算 IC → ... → 15次串行 = 15×T

并行模式（快）:
Episode 1: 并行生成 expr1-15 → 15进程同时计算 IC → 1次并行 ≈ T + overhead
加速比: 约 10-12 倍（实测）
```

### 使用方法
```bash
# 默认并行（15 进程）
python -m Alpha_old.rl_factor_mining.train --method ppo --num-iterations 50

# 调整并行度（建议 max-steps = n-workers）
python -m Alpha_old.rl_factor_mining.train --method ppo --max-steps 20 --n-workers 20

# 禁用并行（串行调试）
python -m Alpha_old.rl_factor_mining.train --method ppo --no-parallel
```

### 性能对比
| 模式 | 每 episode 时间 | 100 episodes 总时间 |
|-----|---------------|-------------------|
| 串行 | ~60 秒 | ~100 分钟 |
| 并行 (15 进程) | ~5 秒 | ~8 分钟 |
| **加速比** | **~12x** | **~12x** |

*注：以上时间为估算，实际取决于数据量和硬件*

## 数据范围说明

### 默认完整模式（推荐用于生产）
- **时间范围**: 2014-06-16 至 2026-03-16（约 **2856 个交易日**）
- **股票数量**: 约 744 只（中证800成分股）
- **IC 计算**: 在全部历史数据上计算，确保因子的稳健性

### 快速测试模式（仅用于调试）
- **时间范围**: 最近 100 天
- **用途**: 快速验证代码能否正常运行
- **注意**: IC 结果不代表真实效果，仅用于检查流程

### 数据过滤逻辑
```
原始数据: 2857 天 × 744 只股票
    ↓ 过滤（每天保留有≥50只股票有数据的日期）
有效数据: 2856 天 × 744 只股票
    ↓ 划分（80%训练，20%验证）
训练集: ~2285 天
验证集: ~571 天
```

## PPO 超参数（可调整）

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE 参数 |
| `clip_eps` | 0.2 | PPO 裁剪阈值 |
| `ppo_epochs` | 4 | 样本复用次数 |
| `batch_size` | 32 | 更新批次大小 |
| `entropy_coef` | 0.01 | 熵奖励（鼓励探索）|
| `value_coef` | 0.5 | 价值损失系数 |

修改位置：`Alpha_old/rl_factor_mining/agent.py::PPOFactorMiner.__init__`

## 输出结果

```
rl_factor_results/
└── ppo/
    ├── ppo_factor_model.pt      # PPO 策略网络+价值网络
    └── ppo_results.json        # 发现的高 IC 因子
```

## 结果格式 (PPO)

```json
{
  "method": "PPO",
  "best_ic": 0.0523,
  "best_formula": "RANK(CORR(CLOSE, VOLUME, 20))",
  "hyperparameters": {
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "ppo_epochs": 4,
    "batch_size": 32
  },
  "top_expressions": [
    {
      "ic": 0.0523,
      "icir": 0.423,
      "formula": "RANK(CORR(CLOSE, VOLUME, 20))"
    }
  ]
}
```

## 算法对比

| 特性 | **PPO (推荐)** | REINFORCE | 遗传算法 |
|------|---------------|-----------|----------|
| 样本效率 | ✅ **高** (复用4次) | ❌ 低 (只用1次) | N/A |
| 训练稳定性 | ✅ **稳定** | ❌ 易震荡 | ✅ 稳定 |
| 收敛速度 | ✅ **快** | 慢 | 中等 |
| 超参数敏感 | ⚠️ 中等 | ❌ 敏感 | ⚠️ 中等 |
| 找到高 IC 因子 | ✅ **效果更好** | 一般 | 随机性强 |

## PPO 核心改进说明

### REINFORCE 的问题
```
Episode 1: 发现 IC=0.05 的好因子 → 策略大更新
Episode 2: 运气差 IC=-0.02    → 策略大反向更新（忘记好策略）
```

### PPO 的解决
```
1. 经验回放缓冲区 → 样本可以复用 4 次
2. 裁剪目标函数 → 限制策略变化幅度（ratio ∈ [0.8, 1.2]）
3. GAE 优势估计 → 更稳定的梯度信号
4. 价值网络 → 准确估计状态价值
```

## 详细文档

- **详细实现文档**: `DETAILED_GUIDE.md`
- **代码测试**: `run_quick_test.py`

## 扩展建议

1. **调整 PPO 超参数**：根据具体数据调整 `clip_eps`, `ppo_epochs`
2. **引入注意力机制**：Tree-LSTM 处理表达式树结构
3. **多目标优化**：同时优化 IC、换手率、最大回撤
4. **预训练策略**：在已知好因子上预训练
5. **分布式训练**：多进程并行评估多个表达式
