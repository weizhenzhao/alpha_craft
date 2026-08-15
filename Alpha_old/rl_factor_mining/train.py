#!/usr/bin/env python3
"""
RL 因子挖掘训练主脚本
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from datetime import datetime
import json
from typing import Optional
from torch.utils.tensorboard import SummaryWriter

# 添加项目根目录到路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from factor_gen.run_alphas191 import prepare_stock_panel
from Alpha_old.rl_factor_mining.environment import FactorMiningEnv
from Alpha_old.rl_factor_mining.agent import PPOFactorMiner
from Alpha_old.rl_factor_mining.expression import FactorExpression, random_expression
from Alpha_old.rl_factor_mining.alpha_factor_pool import AlphaFactorPool


def prepare_data(stock_csv: str, index_excel: str, year: str = '2026',
                 quick_test: bool = False, min_stocks_per_day: int = 50,
                 start_year: int = None, end_year: int = None,
                 val_split_ratio: float = 0.0):
    """
    准备训练（及可选验证）数据。
    
    Args:
        stock_csv: 股票数据路径
        index_excel: 指数数据路径
        year: 数据年份（默认2026，会加载2011-2029年数据用于滚动窗口计算）
        quick_test: 是否快速测试模式（只加载最近100天）
        min_stocks_per_day: 每天至少需要的股票数量（默认50只）
        start_year: 起始年份（如2020，可选）
        end_year: 结束年份（如2025，可选）
        val_split_ratio: 验证集占**有效交易日**比例，区间 (0,1)；**0（默认）表示不划验证集，全部用于训练**。
    """
    print("[1/4] 准备面板数据...")
    panel = prepare_stock_panel(stock_csv, index_excel, year)
    
    # 按年份过滤
    if start_year is not None or end_year is not None:
        dates = panel.index
        if start_year is not None:
            dates = dates[dates.year >= start_year]
        if end_year is not None:
            dates = dates[dates.year <= end_year]
        panel = panel.loc[panel.index.isin(dates)]
        if len(panel) > 0:
            print(f"  [年份过滤] {start_year or '起始'} 至 {end_year or '结束'} 年")
    
    # 快速测试模式：只取最近数据
    if quick_test:
        print("  [快速测试模式] 只使用最近100天数据")
        panel = panel.iloc[-100:]
    
    print(f"  面板形状: {panel.shape}")
    print(f"  日期范围: {panel.index[0]} 至 {panel.index[-1]}")
    
    # 提取 close 和计算未来收益率
    close = panel['close'] if 'close' in panel.columns.get_level_values(0) else panel.xs('close', axis=1, level=0)
    
    # 计算未来1日收益率
    print("[2/4] 计算未来收益率...")
    future_returns = close.shift(-1) / close - 1
    
    # 修复：使用更宽松的过滤条件 - 每天只要有足够多股票有数据就保留
    daily_valid_count = future_returns.notna().sum(axis=1)
    valid_dates = daily_valid_count[daily_valid_count >= min_stocks_per_day].index
    
    panel = panel.loc[panel.index.intersection(valid_dates)]
    future_returns = future_returns.loc[future_returns.index.intersection(valid_dates)]
    
    print(f"  有效日期数: {len(panel.index)}")
    print(f"  股票数量: {len(close.columns)}")
    print(f"  每日最少股票数: {min_stocks_per_day}")
    
    # 划分数据集：默认 val_split_ratio=0 时**全部**作为训练集（不保留验证集）
    print("[3/4] 划分数据集...")
    dates = panel.index
    if val_split_ratio > 0.0 and val_split_ratio < 1.0:
        n = len(dates)
        train_size = int(n * (1.0 - val_split_ratio))
        train_size = max(1, train_size)
        if train_size >= n:
            print(
                f"  [提示] 有效交易日仅 {n} 天，无法按 val_split_ratio={val_split_ratio} 留出验证集，"
                "改为全量训练。"
            )
            train_dates = dates
            train_panel = panel
            train_returns = future_returns
            val_panel = None
            val_returns = None
            print(f"  训练集（全量，无验证集）: {len(train_dates)} 天 ({train_dates[0]} 至 {train_dates[-1]})")
            return train_panel, train_returns, val_panel, val_returns
        train_dates = dates[:train_size]
        val_dates = dates[train_size:]
        train_panel = panel.loc[train_dates]
        train_returns = future_returns.loc[train_dates]
        val_panel = panel.loc[val_dates]
        val_returns = future_returns.loc[val_dates]
        print(f"  训练集: {len(train_dates)} 天 ({train_dates[0]} 至 {train_dates[-1]})")
        print(
            f"  验证集: {len(val_dates)} 天 ({val_dates[0]} 至 {val_dates[-1]}) "
            f"(val_split_ratio={val_split_ratio:.2f})"
        )
    else:
        train_dates = dates
        train_panel = panel
        train_returns = future_returns
        val_panel = None
        val_returns = None
        print(f"  训练集（全量，无验证集）: {len(train_dates)} 天 ({train_dates[0]} 至 {train_dates[-1]})")
    
    return train_panel, train_returns, val_panel, val_returns


def train_ppo(train_panel, train_returns, val_panel, val_returns,
              num_iterations: int = 400,
              num_collection_passes: int = 2,
              num_games: int = 50,
              min_games_for_update: int = 20,
              max_collect_rounds: int = 100,
              replay_buffer_size: int = 20000,
              max_steps: int = 16, max_depth: int = 16,
              batch_size: int = 512,
              save_dir: str = None, use_parallel: bool = True,
              n_workers: int = 4,
              sem_k_max: Optional[int] = 24,
              verbose_games: bool = True,
              clip_eps: float = 0.1,
              ppo_epochs: int = 2,
              lr_policy: float = 2e-4,
              lr_value: float = 2e-4,
              returns_clip_abs: Optional[float] = 1.0,
              min_steps: int = 4):
    """
    训练 PPO 因子挖掘器（批量模式为占位符驱动 MDP：步数上界为 max_steps，完整 α 可提前结束）。
    
    训练组织对齐 AlphaCFG ``run_pool.py``：
    外层 ``num_iterations``；每轮内 ``num_collection_passes`` 趟自对弈 × 每趟 ``num_games`` 局完整 MDP；
    转移写入容量为 ``replay_buffer_size`` 的回放（按整局 FIFO 丢弃）；PPO 更新时 mini-batch 为 ``batch_size``。
    
    Args:
        max_steps: 每回合展开步数上界
        max_depth: 表达式深度上界（与占位符 MDP 截断一致）
        sem_k_max: α-Sem-k 的 K（论文 Table 7）；None 表示不启用长度预算
        batch_size: 从 replay buffer 采样做 PPO 梯度时的 BATCH_SIZE
        replay_buffer_size: 经验回放缓冲区容量（转移条数上限）
        num_games: 每一趟自对弈并行/串行生成的完整局数
        num_collection_passes: 每个外层 iteration 内连续跑几趟（NUM）
        min_games_for_update: 每轮至少收集多少局**有效**（入 buffer）数据后才做 PPO ``update``（默认 20）
        max_collect_rounds: 为凑满 ``min_games_for_update`` 最多重复多少轮「NUM×num_games」尝试（防死循环）
        use_parallel: 是否使用并行批量评估（终端对完整 α 计算 IC）
        n_workers: 并行进程数
        verbose_games: 默认 True 时每局仅打印一行终局汇总（公式+IC+R）；False 或 ``--no-verbose-games`` 关闭
        clip_eps: PPO ratio 裁剪 ε（建议 0.05~0.2，过小易 ratio 失控）
        ppo_epochs: 每批数据上 PPO 更新轮数（降低可减轻对旧 log_prob 的过拟合）
        lr_policy / lr_value: Adam 学习率
        returns_clip_abs: 价值目标 returns 绝对值上限；None 表示不裁剪
        min_steps: 完整 α 至少需要多少步；少于此时 discarded（不入 replay），用于抑制短式剥削（默认 4）
    """
    
    print("\n" + "=" * 60)
    print("强化学习因子挖掘训练 (PPO)")
    print("=" * 60)
    print("训练组织（对齐 AlphaCFG run_pool）:")
    print(
        f"  - num_iterations={num_iterations}, NUM={num_collection_passes}, "
        f"num_games={num_games}；每轮重复收集直至有效局≥{min_games_for_update} "
        f"（最多 {max_collect_rounds} 轮 × {num_collection_passes * num_games} 次尝试）"
    )
    print(f"  - replay_buffer_size={replay_buffer_size}, PPO BATCH_SIZE={batch_size}")
    print(
        f"  - PPO: clip_eps={clip_eps}, ppo_epochs={ppo_epochs}, "
        f"lr_policy={lr_policy:g}, lr_value={lr_value:g}, "
        f"value_loss=MSE, returns_clip={returns_clip_abs if returns_clip_abs else 'off'}"
    )
    print(f"  - 强制最少步数: min_steps={min_steps}（短于此时 discarded）")
    print("PPO 特点:")
    print("  - 样本复用: 每次收集的数据更新多次")
    print("  - 稳定训练: 裁剪目标防止策略突变")
    print("  - 优势估计: GAE 提供更稳定的梯度")
    if sem_k_max is not None:
        print(f"  - α-Sem-k: K = {sem_k_max}（论文 Table 7 长度预算）")
    else:
        print("  - α-Sem-k: 关闭 (sem_k_max=None)")
    if use_parallel:
        print(
            f"  - 并行加速: {n_workers} 进程；批量 MDP：中间 reward=0，终端 reward=|IC|；"
            f"达 max_depth 仍占位则整局丢弃（max_steps={max_steps}, max_depth={max_depth}）"
        )
    print("=" * 60)
    
    # 创建环境
    train_env = FactorMiningEnv(
        train_panel,
        train_returns,
        max_steps=max_steps,
        max_depth=max_depth,
        sem_k_max=sem_k_max,
    )
    val_env = None
    if val_panel is not None and val_returns is not None and len(val_panel) > 0:
        val_env = FactorMiningEnv(
            val_panel,
            val_returns,
            max_steps=max_steps,
            max_depth=max_depth,
            sem_k_max=sem_k_max,
        )
    
    # 创建 PPO 智能体（clip_eps / ppo_epochs / lr 与 Huber+returns 裁剪偏稳定默认）
    agent = PPOFactorMiner(
        asr_embed_dim=128,  # ASR 树编码维度（对齐 AlphaCFG Tree-LSTM 常用 128）
        hidden_dim=128,
        lr_policy=lr_policy,
        lr_value=lr_value,
        gamma=0.99,          # 折扣因子
        gae_lambda=0.95,     # GAE 参数
        clip_eps=clip_eps,   # 建议 0.05~0.2（过小易 Policy loss 爆）
        ppo_epochs=ppo_epochs,
        batch_size=batch_size,
        entropy_coef=0.08,   # 熵奖励（减轻短式坍缩）
        value_coef=0.5,      # 价值损失系数
        nan_penalty_coef=25.0,  # NaN 惩罚：因子 NaN 比例越高惩罚越大（大幅加强）
        replay_buffer_size=replay_buffer_size,
        returns_clip_abs=returns_clip_abs,
    )
    
    # 因子池：仅用于交叉；episode 结束后再按 IC 入池
    expression_pool = AlphaFactorPool(max_size=50)
    for _ in range(20):
        expression_pool.add(random_expression(max_depth=4))
    
    # 创建 TensorBoard 记录器
    if save_dir:
        log_dir = os.path.join(save_dir, 'runs', datetime.now().strftime('%Y%m%d_%H%M%S'))
        writer = SummaryWriter(log_dir)
        print(f"\nTensorBoard 日志目录: {log_dir}")
        print(f"启动命令: tensorboard --logdir={save_dir}/runs --port=6006")
        print(
            "  标量: PPO/Return, PPO/Epsilon, PPO/Games_Collected, PPO/Collect_Rounds, PPO/MinGamesMet, "
            "PPO/Transitions, PPO/Discarded, PPO/Entropy; IC/Episode_Abs, IC/Best_So_Far_Abs; Loss/Policy, Loss/Value"
        )
    else:
        writer = None
        print("\n[警告] 未指定 save_dir，TensorBoard 日志不会保存")
    
    best_ic_overall = 0
    best_formula = ""
    
    # 训练循环（外层 iteration，对齐 AlphaCFG）
    print_interval = max(1, num_iterations // 20)
    
    for iteration in range(num_iterations):
        # epsilon 下限提高：Dirichlet/随机探索更强，避免过早锁死短公式
        epsilon = max(0.22, 0.5 - iteration * 0.4 / max(num_iterations, 1))
        
        stats = agent.train_iteration(
            train_env,
            expression_pool,
            epsilon,
            iteration=iteration,
            num_collection_passes=num_collection_passes,
            num_games=num_games,
            min_games_for_update=min_games_for_update,
            max_collect_rounds=max_collect_rounds,
            use_batch_eval=use_parallel,
            n_workers=n_workers,
            verbose_games=verbose_games,
            min_steps=min_steps,
        )
        # 与 AlphaCFG 一致：先收集进 replay，凑满有效局数后再 PPO 更新（收集阶段不 backward）
        if len(agent.buffer['state_exprs']) > 0 and stats.get('min_games_target_met', False):
            stats.update(agent.update())
        elif len(agent.buffer['state_exprs']) > 0:
            print(
                f"  [跳过 PPO] 有效局 {stats.get('games_collected', 0)} < {min_games_for_update}，"
                "清空本 buffer（下轮重新采）"
            )
            agent.clear_buffer()
        
        if abs(stats['best_ic']) > abs(best_ic_overall):
            best_ic_overall = stats['best_ic']
            best_formula = stats.get('final_expr', '')
            print(f"  *** New Best Overall! Iteration {iteration + 1}: IC={best_ic_overall:.4f} ***")
        
        if stats.get('new_best') and abs(stats['best_ic']) <= abs(best_ic_overall):
            print(f"  [Iteration {iteration + 1}] 本轮最佳因子 IC={stats['best_ic']:.4f}")
        
        if writer:
            writer.add_scalar('PPO/Return', stats['total_reward'], iteration)
            writer.add_scalar('PPO/Epsilon', epsilon, iteration)
            writer.add_scalar('PPO/Games_Collected', float(stats.get('games_collected', 0)), iteration)
            writer.add_scalar('PPO/Collect_Rounds', float(stats.get('collect_rounds', 0)), iteration)
            writer.add_scalar('PPO/MinGamesMet', 1.0 if stats.get('min_games_target_met') else 0.0, iteration)
            writer.add_scalar('PPO/Transitions', float(stats.get('transitions_collected', 0)), iteration)
            writer.add_scalar('PPO/Discarded', 1.0 if stats.get('discarded') else 0.0, iteration)
            writer.add_scalar('IC/Episode_Abs', abs(float(stats.get('best_ic', 0.0))), iteration)
            writer.add_scalar('IC/Best_So_Far_Abs', abs(float(best_ic_overall)), iteration)
            if 'policy_loss' in stats:
                writer.add_scalar('Loss/Policy', stats['policy_loss'], iteration)
                writer.add_scalar('Loss/Value', stats['value_loss'], iteration)
            if 'entropy' in stats:
                writer.add_scalar('PPO/Entropy', stats['entropy'], iteration)
        
        if (iteration + 1) % print_interval == 0 or iteration == num_iterations - 1:
            print(f"\n--- Iteration {iteration + 1}/{num_iterations} ---")
            print(f"  Epsilon: {epsilon:.3f}, Sum Reward (round): {stats['total_reward']:.2f}")
            print(
                f"  Games: ok={stats.get('games_collected', 0)}, discarded={stats.get('games_discarded', 0)}, "
                f"transitions={stats.get('transitions_collected', 0)}"
            )
            print(f"  Round Best IC: {stats['best_ic']:.4f}, Global Best IC: {best_ic_overall:.4f}")
            
            if 'policy_loss' in stats:
                print(f"  Policy Loss: {stats['policy_loss']:.4f}, Value Loss: {stats['value_loss']:.4f}")
            if 'entropy' in stats:
                print(f"  Entropy: {stats['entropy']:.4f}")
            
            if (iteration + 1) % (print_interval * 2) == 0 or iteration == num_iterations - 1:
                if val_env is not None and val_panel is not None and val_returns is not None:
                    val_expr = FactorExpression()
                    val_expr.from_prefix(train_env.current_expr.to_prefix())
                    val_env.current_expr = val_expr
                    try:
                        from Alpha_old.rl_factor_mining.batch_evaluator import BatchEvaluator
                        val_evaluator = BatchEvaluator(val_panel, val_returns, n_workers=1)
                        val_results = val_evaluator.evaluate_batch([val_expr])
                        if val_results and len(val_results) > 0:
                            val_ic = val_results[0]['ic']
                            val_icir = val_results[0]['icir']
                            print(f"  Val IC: {val_ic:.4f}, Val ICIR: {val_icir:.4f}")
                            if abs(val_ic) > abs(best_ic_overall):
                                best_ic_overall = val_ic
                                best_formula = val_expr.to_formula()
                                print(f"  *** New Best Overall (验证集)! ***")
                        else:
                            print(f"  Val IC: N/A (no results)")
                    except Exception as e:
                        print(f"  Validation error: {e}")
                        import traceback
                        print(traceback.format_exc()[:200])
                elif iteration == num_iterations - 1:
                    print("  [无验证集] 未划分 val，IC 均以训练面板为准")
        
        # 丢弃局不入池；否则 episode 结束后按 IC 尝试入池
        if not stats.get('discarded') and stats.get('final_expr'):
            new_expr = FactorExpression()
            try:
                new_expr.from_prefix(train_env.current_expr.to_prefix())
                expression_pool.add_if_good(new_expr, stats['best_ic'], threshold=0.02)
            except Exception:
                pass
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"全局最佳 IC（训练面板）: {best_ic_overall:.4f}")
    print(f"最佳公式: {best_formula}")
    
    # 输出 Top 10（按 Reward 最高排序）
    print("\n--- PPO 训练发现的 Reward 最高因子 Top 10 ---")
    top_exprs = sorted(agent.best_expressions, key=lambda x: x[3] if len(x) > 3 else abs(x[0]), reverse=True)[:10]
    for i, item in enumerate(top_exprs, 1):
        ic, formula, icir = item[0], item[1], item[2]
        reward = item[3] if len(item) > 3 else 0
        print(f"{i}. Reward={reward:.2f}, IC={ic:.4f}, ICIR={icir:.4f}, {formula}")
    
    # 保存模型和结果
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存模型
        model_path = os.path.join(save_dir, 'ppo_factor_model.pt')
        agent.save(model_path)
        print(f"\nPPO 模型已保存: {model_path}")
        
        # 保存结果
        results = {
            'method': 'PPO',
            'best_ic': best_ic_overall,
            'best_formula': best_formula,
            'hyperparameters': {
                'gamma': agent.gamma,
                'gae_lambda': agent.gae_lambda,
                'clip_eps': agent.clip_eps,
                'ppo_epochs': agent.ppo_epochs,
                'lr_policy': lr_policy,
                'lr_value': lr_value,
                'returns_clip_abs': agent.returns_clip_abs,
                'batch_size': agent.batch_size,
                'num_iterations': num_iterations,
                'num_collection_passes': num_collection_passes,
                'num_games': num_games,
                'min_games_for_update': min_games_for_update,
                'max_collect_rounds': max_collect_rounds,
                'replay_buffer_size': replay_buffer_size,
                'max_steps': max_steps,
                'max_depth': max_depth,
                'sem_k_max': sem_k_max,
            },
            'top_expressions': [
                {'reward': float(item[3]) if len(item) > 3 else 0, 'ic': float(item[0]), 'icir': float(item[2]), 'formula': item[1]}
                for item in top_exprs
            ]
        }
        results_path = os.path.join(save_dir, 'ppo_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"结果已保存: {results_path}")
    
    # 关闭 TensorBoard writer
    if writer:
        writer.close()
        print(f"TensorBoard 日志已保存到: {log_dir}")
    
    return agent, best_ic_overall, best_formula


def main():
    parser = argparse.ArgumentParser(description='强化学习因子挖掘训练')
    parser.add_argument('--data-csv', type=str, default=None,
                        help='股票数据 CSV 路径，默认 data/getMktEqud_iFinD_all.csv')
    parser.add_argument('--index-excel', type=str, default=None,
                        help='指数数据 Excel 路径')
    parser.add_argument('--year', type=str, default='2026',
                        help='数据年份（默认2026，会自动加载前后数年用于滚动窗口计算）')
    parser.add_argument('--method', type=str, default='ppo', 
                        choices=['ppo'],
                        help='训练方法: ppo=PPO算法')
    parser.add_argument('--quick-test', action='store_true',
                        help='快速测试模式（只使用最近100天数据，用于调试）')
    parser.add_argument(
        '--num-iterations', type=int, default=400,
        help='外层训练轮数（对齐 AlphaCFG run_pool 的 NUM_ITERATIONS，默认 400）',
    )
    parser.add_argument(
        '--num-collection-passes', type=int, default=2,
        help='每轮 iteration 内自对弈趟数 NUM（默认 2，对应 2×num_games 局）',
    )
    parser.add_argument(
        '--num-games', type=int, default=128,
        help='每一趟自对弈生成的完整 MDP 局数（默认 50）',
    )
    parser.add_argument(
        '--min-games-for-update', type=int, default=256,
        help='每轮至少多少局有效入 buffer 后才 PPO update（默认 20；≤0 则只跑一轮 NUM×num-games，有数据即 update）',
    )
    parser.add_argument(
        '--max-collect-rounds', type=int, default=100,
        help='为凑满 min-games 最多重复多少轮「NUM×num-games」收集（默认 100，防死循环）',
    )
    parser.add_argument(
        '--replay-buffer-size', type=int, default=20000,
        help='经验回放缓冲区容量（转移条数上限，按整局 FIFO；默认 20000）',
    )
    parser.add_argument(
        '--no-verbose-games', action='store_true',
        help='关闭每局一行终局日志（默认每局打印终局公式与 IC）',
    )
    parser.add_argument(
        '--episodes', type=int, default=None,
        help='已弃用：若设置则覆盖 --num-iterations（兼容旧命令行）',
    )
    parser.add_argument('--max-steps', type=int, default=16,
                        help='占位符 MDP：每回合最多展开步数上界（无占位符时提前结束）')
    parser.add_argument('--max-depth', type=int, default=16,
                        help='表达式树深度上界（仍有占位符时触发截断）')
    parser.add_argument(
        '--sem-k-max',
        type=int,
        default=24,
        help='α-Sem-k 长度上界 K（论文 Table 7）；与累计 Δk 比较。设为负数则关闭',
    )
    parser.add_argument('--batch-size', type=int, default=512,
                        help='PPO 从 replay buffer 采样的 mini-batch 大小（默认 512，增大以提升 GPU 利用率）')
    parser.add_argument('--no-parallel', action='store_true',
                        help='禁用并行评估（默认开启并行，每个 episode 的多个表达式同时计算）')
    parser.add_argument('--n-workers', type=int, default=15,
                        help='终端 IC 批量评估的并行进程数（默认15）')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='结果保存目录')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument(
        '--all-years',
        action='store_true',
        help='不按年份过滤（使用 prepare_stock_panel 返回的全时段）；默认使用 2025 全年',
    )
    parser.add_argument(
        '--start-year',
        type=int,
        default=2025,
        help='起始年份（含），默认 2025；与 --all-years 互斥',
    )
    parser.add_argument(
        '--end-year',
        type=int,
        default=2025,
        help='结束年份（含），默认 2025；与 --all-years 互斥',
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.0,
        help='验证集占有效交易日比例 (0~1)，默认 0=不划验证集；例如 0.2 为时间序列后 20%% 做验证',
    )
    parser.add_argument(
        '--clip-eps',
        type=float,
        default=0.1,
        help='PPO ratio 裁剪 ε（建议 0.05~0.2，默认 0.1）',
    )
    parser.add_argument(
        '--ppo-epochs',
        type=int,
        default=2,
        help='每批收集数据上的 PPO 更新轮数（默认 2，减轻对旧 log_prob 过拟合）',
    )
    parser.add_argument(
        '--lr-policy',
        type=float,
        default=2e-4,
        help='策略网络与 ASR 编码器 Adam 学习率（默认 2e-4，与 lr_value 相同）',
    )
    parser.add_argument(
        '--lr-value',
        type=float,
        default=2e-4,
        help='价值头 Adam 学习率（默认 2e-4）',
    )
    parser.add_argument(
        '--returns-clip',
        type=float,
        default=1.0,
        help='价值拟合目标对 returns 按绝对值裁剪；≤0 关闭（默认 1.0）',
    )
    parser.add_argument(
        '--min-steps',
        type=int,
        default=4,
        help='完整 α 最少需要多少步；短于此时 discarded（默认 4，抑制 2-3 步短式）',
    )
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # 数据路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_csv = args.data_csv or os.path.join(base_dir, 'data', 'getMktEqud_iFinD_all.csv')
    index_excel = args.index_excel or os.path.join(base_dir, 'data', '中证800(000906.SH)-历史价格.xlsx')
    
    if not os.path.exists(data_csv):
        print(f"错误: 数据文件不存在 {data_csv}")
        sys.exit(1)
    
    print("=" * 60)
    print("强化学习因子挖掘系统")
    print("=" * 60)
    print(f"数据: {data_csv}")
    print(f"年份: {args.year}")
    if args.quick_test:
        print("[注意] 快速测试模式：只使用最近100天数据")
    elif args.all_years:
        print("[年份过滤] 关闭（--all-years），使用面板全部时段")
    else:
        print(f"[年份过滤] 使用 {args.start_year} 至 {args.end_year} 年的数据")
    
    start_y = None if args.all_years else args.start_year
    end_y = None if args.all_years else args.end_year
    
    # 准备数据（默认 val_ratio=0：不划验证集，全量用于训练）
    train_panel, train_returns, val_panel, val_returns = prepare_data(
        data_csv, index_excel, args.year,
        quick_test=args.quick_test,
        start_year=start_y,
        end_year=end_y,
        val_split_ratio=args.val_ratio,
    )
    
    # 保存目录
    save_dir = args.save_dir or os.path.join(base_dir, 'rl_factor_results')
    
    # 训练
    sem_k_max = None if args.sem_k_max < 0 else args.sem_k_max

    num_iterations = args.episodes if args.episodes is not None else args.num_iterations
    returns_clip_abs = None if args.returns_clip <= 0 else float(args.returns_clip)

    ppo_agent, ppo_best_ic, ppo_best_formula = train_ppo(
        train_panel, train_returns, val_panel, val_returns,
        num_iterations=num_iterations,
        num_collection_passes=args.num_collection_passes,
        num_games=args.num_games,
        min_games_for_update=args.min_games_for_update,
        max_collect_rounds=args.max_collect_rounds,
        replay_buffer_size=args.replay_buffer_size,
        max_steps=args.max_steps,
        max_depth=args.max_depth,
        batch_size=args.batch_size,
        save_dir=os.path.join(save_dir, 'ppo') if save_dir else None,
        use_parallel=not args.no_parallel,
        n_workers=args.n_workers,
        sem_k_max=sem_k_max,
        verbose_games=not args.no_verbose_games,
        clip_eps=args.clip_eps,
        ppo_epochs=args.ppo_epochs,
        lr_policy=args.lr_policy,
        lr_value=args.lr_value,
        returns_clip_abs=returns_clip_abs,
        min_steps=args.min_steps,
    )
    
    print("\n" + "=" * 60)
    print("全部训练完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
