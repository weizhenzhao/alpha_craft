#!/usr/bin/env python3
"""
α-Sem-k：论文 Table 7 的产生式长度增量 Δk 与累计计数 k（Algorithm 2）。

- k 从 0 开始，每应用一条产生式 k ← k + Δk；仅当 k + Δk(production) ≤ K 时允许该步展开。
- 与增量占位符 MDP 对齐：每次 fill 一个空位相当于应用一条产生式，增量取「填入节点类型」对应的 Δk。
"""
from __future__ import annotations

from typing import Optional

from .expression import NodeType, OPERATOR_INFO, RAW_FIELDS


def production_delta_k(node_type: NodeType) -> int:
    """
    论文 Appendix Table 7（与当前算子集合的对应关系）：
    - Expr → Feature / Num / Constant 终结：Δk = 0
    - Expr → UnaryOp(Expr)（无窗一元）：Δk = 1
    - Expr → RollingOp(Expr, Num)（有窗一元）：Δk = 2
    - Expr → BinaryOp(Expr, Expr) 或 (Expr, Const) 等二元：Δk = 2
    - Expr → PairedRollingOp(Expr, Expr, Num)（CORR/COV）：Δk = 3
    """
    if node_type == NodeType.PLACEHOLDER:
        return 0
    if node_type in RAW_FIELDS or node_type == NodeType.CONSTANT:
        return 0
    if node_type not in OPERATOR_INFO:
        return 0

    arity, needs_window, _, _ = OPERATOR_INFO[node_type]
    if node_type in (NodeType.CORR, NodeType.COV):
        return 3
    if arity == 2:
        return 2
    if arity == 1:
        return 2 if needs_window else 1
    return 0


def accumulated_sem_k(root) -> int:
    """对当前树中所有已展开节点求和 Δk（占位符不计）。"""
    if root is None:
        return 0
    if root.node_type == NodeType.PLACEHOLDER:
        return 0

    delta_self = production_delta_k(root.node_type)
    delta_children = sum(accumulated_sem_k(c) for c in root.children)
    return delta_self + delta_children


def can_apply_production(
    current_k: int,
    node_type: NodeType,
    sem_k_max: Optional[int],
) -> bool:
    """若 sem_k_max 为 None 则不做 K 约束。"""
    if sem_k_max is None:
        return True
    dk = production_delta_k(node_type)
    return current_k + dk <= sem_k_max
