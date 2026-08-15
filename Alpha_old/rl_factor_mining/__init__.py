"""
强化学习因子挖掘 (RL Factor Mining)
基于 PPO (Proximal Policy Optimization) 算法，使用表达式树表示因子公式，以 IC 作为奖励信号。
"""
from .expression import FactorExpression, ExpressionEvaluator, ALL_ACTIONS, copy_node
from .environment import FactorMiningEnv
from .agent import PolicyNetwork, ValueNetwork, SharedPolicyValueNet, PPOFactorMiner
from .asr_encoder import ASRTreeEncoder, clone_expression

__all__ = [
    'FactorExpression',
    'ExpressionEvaluator',
    'ALL_ACTIONS',
    'copy_node',
    'FactorMiningEnv',
    'PolicyNetwork',
    'ValueNetwork',
    'SharedPolicyValueNet',
    'PPOFactorMiner',
    'ASRTreeEncoder',
    'clone_expression',
]
