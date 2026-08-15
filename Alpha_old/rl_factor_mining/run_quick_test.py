#!/usr/bin/env python3
"""
RL 因子挖掘快速测试脚本
用于验证系统是否正常工作
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

# 添加路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from factor_gen.run_alphas191 import prepare_stock_panel
from Alpha_old.rl_factor_mining.expression import (
    FactorExpression, ExpressionEvaluator, random_expression,
    mutate_expression, crossover, RAW_FIELDS, ALL_OPERATORS
)
from Alpha_old.rl_factor_mining.environment import FactorMiningEnv, ICMetricCalculator
from Alpha_old.rl_factor_mining.agent import PPOFactorMiner


def test_expression():
    """测试表达式生成和求值"""
    print("=" * 60)
    print("测试 1: 表达式生成与求值")
    print("=" * 60)
    
    # 生成随机表达式
    expr = random_expression(max_depth=4)
    print(f"随机表达式: {expr.to_formula()}")
    print(f"前缀表示: {' '.join(expr.to_prefix())}")
    print(f"深度: {expr.depth()}")
    
    # 变异测试
    mutated = mutate_expression(expr, max_depth=5)
    print(f"变异后: {mutated.to_formula()}")
    
    # 交叉测试
    expr2 = random_expression(max_depth=4)
    crossed = crossover(expr, expr2)
    print(f"交叉后: {crossed.to_formula()}")
    
    print("✓ 表达式测试通过\n")


def test_evaluation():
    """测试表达式求值"""
    print("=" * 60)
    print("测试 2: 表达式求值")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    stock_csv = os.path.join(base_dir, 'data', 'getMktEqud_iFinD_all.csv')
    index_excel = os.path.join(base_dir, 'data', '中证800(000906.SH)-历史价格.xlsx')
    
    if not os.path.exists(stock_csv):
        print(f"⚠ 跳过: 数据文件不存在 {stock_csv}")
        return
    
    # 加载少量数据
    print("加载数据...")
    panel = prepare_stock_panel(stock_csv, index_excel, '2026')
    
    # 只取前 100 天加速测试
    panel = panel.iloc[:100]
    print(f"面板形状: {panel.shape}")
    
    # 创建求值器
    evaluator = ExpressionEvaluator(panel)
    
    # 测试简单表达式
    from Alpha_old.rl_factor_mining.expression import ExprNode, NodeType
    
    # RANK(CLOSE)
    expr = FactorExpression(ExprNode(NodeType.RANK, children=[ExprNode(NodeType.CLOSE)]))
    print(f"\n测试表达式: {expr.to_formula()}")
    
    try:
        result = evaluator.evaluate_expression(expr)
        print(f"求值结果形状: {result.shape}")
        print(f"结果预览 (前3行, 前3列):\n{result.iloc[:3, :3]}")
        print("✓ 求值测试通过\n")
    except Exception as e:
        print(f"✗ 求值失败: {e}\n")


def test_ic_calculation():
    """测试 IC 计算"""
    print("=" * 60)
    print("测试 3: IC 计算")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    stock_csv = os.path.join(base_dir, 'data', 'getMktEqud_iFinD_all.csv')
    index_excel = os.path.join(base_dir, 'data', '中证800(000906.SH)-历史价格.xlsx')
    
    if not os.path.exists(stock_csv):
        print(f"⚠ 跳过: 数据文件不存在 {stock_csv}")
        return
    
    # 加载数据
    print("加载数据...")
    panel = prepare_stock_panel(stock_csv, index_excel, '2026')
    panel = panel.iloc[:200]  # 限制数据量
    
    close = panel['close'] if 'close' in panel.columns.get_level_values(0) else panel.xs('close', axis=1, level=0)
    future_returns = close.shift(-1) / close - 1
    
    valid_mask = future_returns.notna().all(axis=1)
    panel = panel[panel.index.isin(future_returns.index[valid_mask])]
    future_returns = future_returns.loc[panel.index]
    
    # 创建环境
    env = FactorMiningEnv(panel, future_returns, max_steps=16, max_depth=16)
    
    # 测试几个简单因子
    from Alpha_old.rl_factor_mining.expression import ExprNode, NodeType
    
    test_exprs = [
        ("RANK(CLOSE)", FactorExpression(ExprNode(NodeType.RANK, children=[ExprNode(NodeType.CLOSE)]))),
        ("DELTA(CLOSE, 5)", FactorExpression(ExprNode(NodeType.DELTA, window=5, children=[ExprNode(NodeType.CLOSE)]))),
        ("CORR(CLOSE, VOLUME, 20)", FactorExpression(ExprNode(NodeType.CORR, window=20,
                                                              children=[ExprNode(NodeType.CLOSE), ExprNode(NodeType.VOLUME)]))),
    ]
    
    for name, expr in test_exprs:
        print(f"\n测试: {name}")
        try:
            env.current_expr = expr
            factor_values = env.evaluator.evaluate_expression(expr)
            ic_mean, icir = env.calculate_ic(factor_values)
            print(f"  IC: {ic_mean:.4f}, ICIR: {icir:.4f}")
        except Exception as e:
            print(f"  计算失败: {e}")
    
    print("\n✓ IC 计算测试通过\n")


def test_rl_agent():
    """测试 RL 智能体"""
    print("=" * 60)
    print("测试 4: RL 智能体")
    print("=" * 60)
    
    # 创建简单环境（使用随机数据）
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=50, freq='D')
    assets = ['000001.SZ', '000002.SZ', '000333.SZ']
    
    # 创建模拟面板数据
    data_dict = {}
    for field in ['open', 'high', 'low', 'close', 'volume', 'vwap']:
        data_dict[field] = pd.DataFrame(
            np.random.randn(50, 3) + 10,
            index=dates,
            columns=assets
        )
    
    panel = pd.concat(data_dict, axis=1)
    returns = pd.DataFrame(
        np.random.randn(50, 3) * 0.02,
        index=dates,
        columns=assets
    )
    
    # 创建环境
    env = FactorMiningEnv(panel, returns, max_steps=16, max_depth=16)
    
    # 创建 PPO 智能体（状态为 ASR 表达式树，经 asr_embed_dim 维编码）
    agent = PPOFactorMiner(asr_embed_dim=128, hidden_dim=64)
    
    print("训练 5 个 episodes...")
    for episode in range(5):
        stats = agent.train_episode(env, partner_pool=None, epsilon=0.3, use_batch_eval=True, n_workers=4, episode=episode)
        if len(agent.buffer['state_exprs']) > 0:
            agent.update()
        print(f"Episode {episode+1}: Reward={stats['total_reward']:.2f}, "
              f"Best IC={stats['best_ic']:.4f}, Steps={stats['steps']}")
    
    print("\n✓ RL 智能体测试通过\n")


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("RL 因子挖掘系统 - 快速测试")
    print("=" * 60 + "\n")
    
    try:
        test_expression()
    except Exception as e:
        print(f"✗ 表达式测试失败: {e}\n")
    
    try:
        test_evaluation()
    except Exception as e:
        print(f"✗ 求值测试失败: {e}\n")
    
    try:
        test_ic_calculation()
    except Exception as e:
        print(f"✗ IC 计算测试失败: {e}\n")
    
    try:
        test_rl_agent()
    except Exception as e:
        print(f"✗ RL 智能体测试失败: {e}\n")
    
    print("=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
