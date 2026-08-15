#!/usr/bin/env python3
"""
AlphaCFG 风格语义约束（论文 §3.2）：
- 非平凡：表达式须至少包含一个行情特征叶子（非纯常数+算子）
- Corr/Cov（PairedRollingOp）：两侧须为时变序列语义；**禁止常数直接作操作数**；
  完整树还要求两侧子树均含至少一个 RAW 价量特征叶子。
"""
from typing import Tuple, Optional

# 延迟导入避免循环


def subtree_contains_raw_feature(node) -> bool:
    """子树是否出现至少一个 RAW_FIELDS 叶子（行情特征）"""
    from .expression import RAW_FIELDS, NodeType

    if node is None:
        return False
    if node.node_type in RAW_FIELDS:
        return True
    return any(subtree_contains_raw_feature(c) for c in node.children)


def _corr_cov_children_valid(node) -> bool:
    """Corr/Cov：不许 const 直接作子节点；完整子树须含行情特征叶子。"""
    from .expression import NodeType

    if node.node_type not in (NodeType.CORR, NodeType.COV):
        return True
    if len(node.children) < 2:
        return False
    a, b = node.children[0], node.children[1]
    # 论文 time-series consistency：配对滚动算子不允许常数操作数
    if a.node_type == NodeType.CONSTANT or b.node_type == NodeType.CONSTANT:
        return False
    return subtree_contains_raw_feature(a) and subtree_contains_raw_feature(b)


def corr_cov_slot_allows_node_type(parent_op, child_idx: int, left_child, candidate) -> bool:
    """
    增量构建时：在 CORR/COV 下填充左(0)/右(1)空位时，candidate 是否允许。
    - 两侧均禁止直接填 Constant。
    - 填右子前（最左展开保证左子已完整）：左子树须已含 RAW 特征。
    """
    from .expression import NodeType

    if parent_op is None or parent_op not in (NodeType.CORR, NodeType.COV):
        return True
    if candidate == NodeType.CONSTANT:
        return False
    if child_idx == 1 and left_child is not None:
        if not subtree_contains_raw_feature(left_child):
            return False
    return True


def validate_alpha_semantics(root) -> Tuple[bool, str]:
    """
    检查整棵树是否满足语义约束。

    Returns:
        (True, "") 合法
        (False, reason) 不合法
    """
    if root is None:
        return False, "empty"

    if not subtree_contains_raw_feature(root):
        return False, "trivial_no_raw_feature"

    def walk(n) -> Tuple[bool, str]:
        if n is None:
            return True, ""
        if not _corr_cov_children_valid(n):
            return False, "corr_cov_requires_raw_feature_both_sides"
        for c in n.children:
            ok, msg = walk(c)
            if not ok:
                return ok, msg
        return True, ""

    return walk(root)
