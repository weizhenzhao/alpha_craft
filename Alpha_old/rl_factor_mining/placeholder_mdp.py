#!/usr/bin/env python3
"""
占位符驱动的因子表达式 MDP（对齐 AlphaCFG：以 Q/J/num 式空位消尽为终止信号）。

- 每步在前缀「线性状态串」上从左扫描，展开 **最左** 的 Q / J / num（与官方 alpha_env.step 一致）；
  树侧等价于 fill_slot(leftmost_placeholder_slot_index)。
- 语义（论文 §3.2）：CORR/COV 下禁止 const 直接作子节点；填右子前左子树须已含 RAW 价量特征。
- α-Sem-k（论文 Table 7 + Algorithm 2）：累计长度 k，仅允许 k + Δk(产生式) ≤ K 的展开（sem_k_max=None 关闭）。
- 初态：与官方 [AlphaCFG alpha_env](https://github.com/HanYang544/AlphaCFG) 一致，仅为单根 **Q**（线性串等价 `state=['Q']`）。
- 终止：表达式 is_complete()；或达到 env.max_steps / env.max_depth（不完整截断）。
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .alpha_sem_k import accumulated_sem_k, can_apply_production
from .asr_encoder import clone_expression
from .expression import (
    ALL_ACTIONS,
    ALL_OPERATORS,
    FactorExpression,
    ExprNode,
    NodeType,
    OPERATOR_INFO,
    RAW_FIELDS,
)
from .expression_grammar import get_valid_fields_for_binary_op
from .expression_semantics import corr_cov_slot_allows_node_type


def initial_partial_expression(
    episode: int = 0,
    rng: Optional[random.Random] = None,
    sem_k_max: Optional[int] = None,
) -> FactorExpression:
    """
    与官方 AlphaCFG ``CFG-Sem-k/env/alpha_env.py`` 的 ``reset()`` 一致：
    初始仅为单一起始非终结符 **Q**（前缀线性串等价 ``['Q']``，累计 k=0）。

    参数 ``episode`` / ``rng`` / ``sem_k_max`` 保留以兼容既有调用，当前不改变初态。
    """
    return FactorExpression(ExprNode(NodeType.PLACEHOLDER, ph_kind='Q'))


def _count_operator_occurrences(root) -> "dict":
    """统计表达式中各算子出现次数，用于结构惩罚。"""
    from .expression import OPERATOR_INFO

    counts = {}
    if root is None:
        return counts

    def walk(node):
        if node is None:
            return
        nt = node.node_type
        if nt in OPERATOR_INFO:
            key = nt.value if hasattr(nt, "value") else str(nt)
            counts[key] = counts.get(key, 0) + 1
        for child in node.children:
            walk(child)

    walk(root)
    return counts


def compute_structural_penalty(expr: FactorExpression, max_same_op: int = 3, penalty_per_extra: float = 0.3) -> float:
    """
    计算结构惩罚：
    - 同一算子出现超过 max_same_op 次，每多一次扣 penalty_per_extra
    - 用于减少 SUM(SUM(SUM(...))) 等重复嵌套
    """
    counts = _count_operator_occurrences(expr.root)
    penalty = 0.0
    for op, cnt in counts.items():
        if cnt > max_same_op:
            penalty += (cnt - max_same_op) * penalty_per_extra
    return penalty


def _base_valid_expansions_for_leftmost_slot(expr: FactorExpression) -> List[NodeType]:
    """不含 α-Sem-k / CORR 额外过滤的基础合法集（含：禁止一元算子自我嵌套）。"""
    slots = expr.find_empty_slots()
    if not slots:
        return []

    slot_idx = expr.leftmost_placeholder_slot_index()
    if slot_idx >= len(slots):
        slot_idx = 0

    if expr.root and expr.root.node_type == NodeType.PLACEHOLDER:
        return list(ALL_ACTIONS)

    parent_path, child_idx = slots[slot_idx]
    parent = expr._get_node_at_path(parent_path) if parent_path else expr.root
    if parent is None or parent.node_type not in OPERATOR_INFO:
        return list(ALL_ACTIONS)

    arity, _, _, _ = OPERATOR_INFO[parent.node_type]

    # === 规则：禁止一元算子自我嵌套 ===
    # 若 parent 是一元且 child_idx=0（唯一的子节点），不允许再选与 parent 相同的算子
    # 这可以显著减少 SUM(SUM(SUM(...))) 这类左深链
    forbidden_types = set()
    if arity == 1 and child_idx == 0:
        forbidden_types.add(parent.node_type)

    if arity == 1:
        return [a for a in ALL_ACTIONS if a not in forbidden_types]

    if child_idx == 0:
        return [a for a in ALL_ACTIONS if a not in forbidden_types]

    left = parent.children[0] if parent.children else None
    valid_field_names = get_valid_fields_for_binary_op(
        parent.node_type.value, 1, left
    )
    valid_fields = [NodeType(f) for f in valid_field_names]
    base = list(dict.fromkeys(valid_fields + list(ALL_OPERATORS)))
    return [a for a in base if a not in forbidden_types]


def _valid_expansions_for_leftmost_slot(
    expr: FactorExpression,
    sem_k_max: Optional[int] = None,
) -> List[NodeType]:
    """线性串最左空位：语法 + CORR/COV 语义 + α-Sem-k。"""
    slots = expr.find_empty_slots()
    if not slots:
        return []

    slot_idx = expr.leftmost_placeholder_slot_index()
    if slot_idx >= len(slots):
        slot_idx = 0

    parent_path, child_idx = slots[slot_idx]
    parent = expr._get_node_at_path(parent_path) if parent_path else expr.root
    left_for_corr = None
    if (
        parent is not None
        and parent.node_type in (NodeType.CORR, NodeType.COV)
        and child_idx == 1
        and parent.children
    ):
        left_for_corr = parent.children[0]

    base = _base_valid_expansions_for_leftmost_slot(expr)
    k0 = accumulated_sem_k(expr.root) if expr.root else 0

    out: List[NodeType] = []
    for nt in base:
        if not can_apply_production(k0, nt, sem_k_max):
            continue
        pop = parent.node_type if parent is not None else None
        if not corr_cov_slot_allows_node_type(pop, child_idx, left_for_corr, nt):
            continue
        out.append(nt)

    if not out:
        # 保证至少能向完整 α 推进：优先仅 RAW（Δk=0）
        for f in RAW_FIELDS:
            if not can_apply_production(k0, f, sem_k_max):
                continue
            if not corr_cov_slot_allows_node_type(
                parent.node_type if parent else None,
                child_idx,
                left_for_corr,
                f,
            ):
                continue
            out.append(f)

    return out


def expand_first_placeholder(
    expr: FactorExpression,
    chosen: NodeType,
    max_depth: int,
    rng: random.Random,
    sem_k_max: Optional[int] = None,
) -> Tuple[FactorExpression, NodeType, bool]:
    """
    在线性串最左 Q/J/num 对应空位上展开 chosen（不修改 expr 本体）。

    Returns:
        (新表达式, 实际使用的节点类型, fill_slot 是否成功)
        若深度越界或非法，会修复为合法类型（仍返回实际使用的类型）。
    """
    out = clone_expression(expr)
    if not out.has_empty_slots():
        return out, chosen, False

    valid = _valid_expansions_for_leftmost_slot(out, sem_k_max=sem_k_max)
    if valid and chosen not in valid:
        chosen = rng.choice(valid)

    window: Optional[int] = None
    if chosen in OPERATOR_INFO:
        _, needs_w, mn, mx = OPERATOR_INFO[chosen]
        if needs_w and mn is not None and mx is not None:
            window = rng.randint(mn, mx)

    slot_idx = out.leftmost_placeholder_slot_index()
    ok = out.fill_slot(slot_idx, chosen, window)
    if not ok:
        out = clone_expression(expr)
        valid_fb = _valid_expansions_for_leftmost_slot(out, sem_k_max=sem_k_max)
        pool = valid_fb if valid_fb else list(RAW_FIELDS)
        chosen = rng.choice(pool)
        ok = out.fill_slot(out.leftmost_placeholder_slot_index(), chosen, None)

    if out.depth() > max_depth:
        out = clone_expression(expr)
        valid_fb = _valid_expansions_for_leftmost_slot(out, sem_k_max=sem_k_max)
        pool = valid_fb if valid_fb else list(RAW_FIELDS)
        chosen = rng.choice(pool)
        ok = out.fill_slot(out.leftmost_placeholder_slot_index(), chosen, None)

    return out, chosen, ok


def should_truncate_episode(expr: FactorExpression, step_count: int, max_steps: int, max_depth: int) -> bool:
    """是否因步数或深度上限结束 episode（允许不完整 α）。"""
    if step_count >= max_steps:
        return True
    if max_depth > 0 and expr.depth() >= max_depth and expr.has_empty_slots():
        return True
    return False


def incomplete_at_max_depth(expr: FactorExpression, max_depth: int) -> bool:
    """
    是否因「达到 max_depth 仍含占位符」而处于未完成截断态。
    与 ``should_truncate_episode`` 的深度分支一致；此类轨迹应丢弃、不入 replay。
    """
    if max_depth <= 0 or expr is None or expr.root is None:
        return False
    return not expr.is_complete() and expr.depth() >= max_depth and expr.has_empty_slots()
