#!/usr/bin/env python3
"""
因子挖掘环境 - 用于强化学习训练
状态: 当前表达式 + 历史统计特征
奖励: 仅当得到完整且语义合法 α 时，终端 R=|IC(f)|；中间步 R=0。
      串行 mutate 模式下 terminal_ic_reward_only=True 时与上一致。
"""

import math
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from .expression import FactorExpression, ExpressionEvaluator, random_expression
from .expression_semantics import validate_alpha_semantics
import warnings
warnings.filterwarnings('ignore')


class FactorMiningEnv:
    """因子挖掘环境"""
    
    def __init__(self, panel_data: pd.DataFrame, returns: pd.DataFrame,
                 max_steps: int = 16, max_depth: int = 16,
                 ic_threshold: float = 0.04,
                 terminal_ic_reward_only: bool = True,
                 sem_k_max: Optional[int] = None):
        """
        panel_data: 面板数据 (MultiIndex columns)
        returns: 未来收益率 (date x asset)
        max_steps: 占位符驱动 MDP 下「每回合最多展开步数」上限（无占位符时可提前结束）
        max_depth: 表达式深度上限；若已达该深度仍有占位符，则截断 episode（不完整 α 无 IC）
        ic_threshold: IC 阈值，高于此值给予额外奖励
        terminal_ic_reward_only: True 时与 AlphaCFG 一致——中间步不求 IC、reward=0，
            仅在最后一步对完整 α 计算 IC/奖励；False 为逐步稠密奖励（旧行为）。
        sem_k_max: α-Sem-k 长度上界 K（论文 Table 7 / Algorithm 2）；累计 k 超过则不能再选 Δk>0 的产生式。
            设为 None 关闭该约束。
        """
        self.evaluator = ExpressionEvaluator(panel_data)
        self.returns = returns
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.ic_threshold = ic_threshold
        self.terminal_ic_reward_only = terminal_ic_reward_only
        self.sem_k_max = sem_k_max
        
        self.current_expr = None
        self.current_step = 0
        self.best_ic = 0
        self.expr_history = []
        
        # 有效日期（去除 NaN）
        self.valid_dates = returns.index
        
    def reset(self) -> FactorExpression:
        """重置环境，生成随机初始表达式"""
        self.current_expr = random_expression(max_depth=3)
        self.current_step = 0
        self.expr_history = []
        return self.current_expr
    
    def calculate_ic(self, factor_values: pd.DataFrame) -> Tuple[float, float]:
        """
        计算 IC (秩相关系数) 和 ICIR
        返回: (ic_mean, icir)
        """
        # 展平 factor 和 returns
        factor_flat = factor_values.stack()
        returns_flat = self.returns.stack()
        
        # 对齐索引
        common_idx = factor_flat.index.intersection(returns_flat.index)
        if len(common_idx) < 100:
            return 0.0, 0.0
        
        factor_aligned = factor_flat.loc[common_idx]
        returns_aligned = returns_flat.loc[common_idx]
        
        # 按日期分组计算秩相关系数
        dates = factor_aligned.index.get_level_values(0)
        unique_dates = np.unique(dates)
        
        ic_list = []
        for dt in unique_dates:
            mask = dates == dt
            f_day = factor_aligned[mask]
            r_day = returns_aligned[mask]
            
            if len(f_day) < 5:
                continue
            
            # 转换为秩
            f_rank = f_day.rank()
            r_rank = r_day.rank()
            
            # 计算 Spearman 相关系数
            ic = f_rank.corr(r_rank, method='spearman')
            if not np.isnan(ic):
                ic_list.append(ic)
        
        if len(ic_list) < 10:
            return 0.0, 0.0
        
        ic_mean = np.mean(ic_list)
        ic_std = np.std(ic_list)
        icir = ic_mean / (ic_std + 1e-6)
        
        return ic_mean, icir
    
    def step(self, action: Dict) -> Tuple[FactorExpression, float, bool, Dict]:
        """
        执行动作，返回 (next_state, reward, done, info)
        action: {'type': 'mutate'|'crossover'|'extend'|'shrink', 
                'partner': optional FactorExpression for crossover}
        """
        from .expression import mutate_expression, crossover
        
        done = False
        reward = 0.0
        info = {}
        
        # 执行动作修改表达式
        action_type = action.get('type', 'mutate')
        
        if action_type == 'mutate':
            self.current_expr = mutate_expression(self.current_expr, self.max_depth)
        elif action_type == 'crossover' and 'partner' in action:
            self.current_expr = crossover(self.current_expr, action['partner'])
        elif action_type == 'extend':
            # 扩展表达式深度
            if self.current_expr.depth() < self.max_depth:
                self.current_expr = mutate_expression(self.current_expr, self.max_depth)
        elif action_type == 'shrink':
            # 简化表达式 - 随机选择一个子树替换
            self.current_expr = mutate_expression(self.current_expr, max_depth=3)
        
        # AlphaCFG 风格：中间步不算 IC（由 V(s)/GAE 学中间状态）；仅终端步给真实 IC 奖励
        is_terminal_step = self.current_step == self.max_steps - 1
        should_eval_ic = (not self.terminal_ic_reward_only) or is_terminal_step
        
        if not should_eval_ic:
            reward = 0.0
            self.expr_history.append({
                'step': self.current_step,
                'expr': self.current_expr.to_formula(),
                'ic': None,
                'icir': None,
                'depth': self.current_expr.depth()
            })
        else:
            # 评估完整表达式（含语义：非平凡、Corr/Cov 双侧须含行情特征）
            try:
                sem_ok, sem_reason = validate_alpha_semantics(self.current_expr.root)
                if not sem_ok:
                    # 论文：仅完整合法 α 有 IC 型奖励；语义不通过则 R=0（不用负惩罚）
                    reward = 0.0
                    info['semantic_ok'] = False
                    info['semantic_error'] = sem_reason
                    info['ic'] = 0.0
                    info['icir'] = 0.0
                    self.expr_history.append({
                        'step': self.current_step,
                        'expr': self.current_expr.to_formula(),
                        'ic': 0.0,
                        'icir': 0.0,
                        'depth': self.current_expr.depth()
                    })
                else:
                    factor_values = self.evaluator.evaluate_expression(self.current_expr)
                    ic_mean, icir = self.calculate_ic(factor_values)
                    
                    self.expr_history.append({
                        'step': self.current_step,
                        'expr': self.current_expr.to_formula(),
                        'ic': ic_mean,
                        'icir': icir,
                        'depth': self.current_expr.depth()
                    })
                    
                    # 终端奖励 R = |IC(f)|（日均 IC；仅完整合法 α）
                    _ic = float(ic_mean)
                    reward = abs(_ic) if math.isfinite(_ic) else 0.0
                    # ---------- 旧版工程化 reward（已停用）----------
                    # reward = abs(ic_mean) * 100
                    # if abs(ic_mean) > self.ic_threshold:
                    #     reward += abs(ic_mean) * 200
                    # if icir > 0.3:
                    #     reward += icir * 50
                    # depth_penalty = max(0, self.current_expr.depth() - 5) * 0.5
                    # reward -= depth_penalty
                    
                    if abs(ic_mean) > abs(self.best_ic):
                        self.best_ic = ic_mean
                        info['new_best'] = True
                        info['best_ic'] = ic_mean
                        info['best_icir'] = icir
                        info['best_expr'] = self.current_expr.to_formula()
                    
                    info['ic'] = ic_mean
                    info['icir'] = icir
                    info['semantic_ok'] = True
                    
            except Exception as e:
                reward = 0.0
                info['error'] = str(e)
        
        self.current_step += 1
        
        if self.current_step >= self.max_steps:
            done = True
        
        # 稠密奖励模式下原可提前结束并加 bonus；论文策略下不再叠加额外 reward
        # if not self.terminal_ic_reward_only and abs(self.best_ic) > 0.05:
        #     done = True
        #     reward += 50
        
        return self.current_expr, reward, done, info
    
    def get_state_vector(self) -> np.ndarray:
        """增强版状态向量 - 33维，包含字段统计、完整运算符、深度分布（去掉best_ic）"""
        from .expression import RAW_FIELDS, OPERATOR_INFO, NodeType
        
        features = []
        
        if self.current_expr.root is None:
            return np.zeros(33)
        
        # 1. 基础特征（3维 - 去掉best_ic）
        features.append(self.current_expr.depth())
        features.append(self.current_expr.root.node_count())
        features.append(self.current_step)
        
        # 2. 字段使用统计（6 维，RAW_FIELDS 价量叶子）
        field_counts = {f.value: 0 for f in RAW_FIELDS}
        def count_fields(node):
            if node.node_type in RAW_FIELDS:
                field_counts[node.node_type.value] += 1
            for child in node.children:
                count_fields(child)
        count_fields(self.current_expr.root)
        features.extend([field_counts[f.value] for f in RAW_FIELDS])
        
        # 3. 完整运算符统计（20维）
        op_counts = {}
        def count_ops(node):
            if node.node_type in OPERATOR_INFO:
                op_counts[node.node_type.value] = op_counts.get(node.node_type.value, 0) + 1
            for child in node.children:
                count_ops(child)
        count_ops(self.current_expr.root)
        
        # 所有20种运算符（12一元+8二元）
        all_operators = ['rank', 'abs', 'sign', 'log', 'delta', 'delay', 
                         'sum', 'mean', 'std', 'tsmax', 'tsmin', 'tsrank',
                         'add', 'sub', 'mul', 'div', 'max', 'min', 'corr', 'cov']
        for op in all_operators:
            features.append(op_counts.get(op, 0))
        
        # 4. 深度分布（5维）
        depth_counts = {d: 0 for d in range(1, 6)}
        def count_depth(node, depth):
            depth_counts[min(depth, 5)] += 1
            for child in node.children:
                count_depth(child, depth + 1)
        count_depth(self.current_expr.root, 1)
        features.extend([depth_counts[d] for d in range(1, 6)])
        
        # 5. 当前操作位置（5维独热）
        current_depth = min(self.current_expr.depth(), 5)
        position_onehot = [1 if i == current_depth else 0 for i in range(1, 6)]
        features.extend(position_onehot)
        
        # 总计：3 + 6 + 20 + 5 + 5 = 39 维，截取到 33 维
        features = features[:33]
        
        return np.array(features, dtype=np.float32)
    
    def get_state_expression(self) -> 'FactorExpression':
        """
        ASR 状态：当前表达式树（与 AlphaCFG 论文中的抽象语法表示一致）。
        PPO 策略/价值网络应使用 ASR 编码器对该树编码，而非手工统计向量。
        """
        from .expression import FactorExpression
        if self.current_expr is None:
            return FactorExpression(None)
        from .asr_encoder import clone_expression
        return clone_expression(self.current_expr)


class ICMetricCalculator:
    """IC 指标计算器 - 用于批量评估"""
    
    @staticmethod
    def calculate_ic_metrics(factor_df: pd.DataFrame, returns_df: pd.DataFrame,
                             min_observations: int = 5) -> Dict:
        """
        计算因子的 IC 相关指标
        
        Args:
            factor_df: 因子值 DataFrame (date x asset)
            returns_df: 未来收益率 DataFrame (date x asset)
            min_observations: 每天最少观测数
        
        Returns:
            dict: {'ic_mean': ..., 'ic_std': ..., 'icir': ..., 'ic_positive_ratio': ...}
        """
        # 展平
        factor_flat = factor_df.stack()
        returns_flat = returns_df.stack()
        
        # 对齐
        common_idx = factor_flat.index.intersection(returns_flat.index)
        if len(common_idx) < 100:
            return {'ic_mean': 0, 'ic_std': 0, 'icir': 0, 'ic_positive_ratio': 0}
        
        factor_aligned = factor_flat.loc[common_idx]
        returns_aligned = returns_flat.loc[common_idx]
        
        dates = factor_aligned.index.get_level_values(0)
        unique_dates = np.unique(dates)
        
        ic_list = []
        for dt in unique_dates:
            mask = dates == dt
            f_day = factor_aligned[mask]
            r_day = returns_aligned[mask]
            
            if len(f_day) < min_observations:
                continue
            
            # Spearman 秩相关
            try:
                ic = f_day.corr(r_day, method='spearman')
                if not np.isnan(ic):
                    ic_list.append(ic)
            except:
                continue
        
        if len(ic_list) < 10:
            return {'ic_mean': 0, 'ic_std': 0, 'icir': 0, 'ic_positive_ratio': 0}
        
        ic_mean = np.mean(ic_list)
        ic_std = np.std(ic_list)
        icir = ic_mean / (ic_std + 1e-6)
        ic_positive_ratio = np.sum(np.array(ic_list) > 0) / len(ic_list)
        
        return {
            'ic_mean': ic_mean,
            'ic_std': ic_std,
            'icir': icir,
            'ic_positive_ratio': ic_positive_ratio,
            'ic_count': len(ic_list)
        }
