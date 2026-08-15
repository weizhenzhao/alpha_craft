#!/usr/bin/env python3
"""
ASR（抽象语法树）状态编码 — 与 AlphaCFG 思路一致：表达式树 → 定长向量。
实现为可微的递归编码器（子树聚合 + 对称/有序分支），不依赖 DGL。
"""

from __future__ import annotations

import math
from typing import List, Optional, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .expression import ExprNode, FactorExpression

from .expression import NodeType, copy_node


# 与 AlphaCFG 附录 F 类似：对称二元、Corr/Cov 两操作数顺序不敏感
_SYMMETRIC_BINARY = {NodeType.ADD, NodeType.MUL, NodeType.MAX, NodeType.MIN}
_PAIRED_TS = {NodeType.CORR, NodeType.COV}  # 两子表达式 + 父节点 window


def clone_expression(fe: Optional["FactorExpression"]) -> "FactorExpression":
    """深拷贝表达式树，供轨迹缓冲存储 ASR 状态。"""
    from .expression import FactorExpression

    if fe is None or fe.root is None:
        return FactorExpression(None)
    return FactorExpression(copy_node(fe.root))


class ASRTreeEncoder(nn.Module):
    """
    将 ExprNode 树递归编码为固定维度向量（根节点表示）。
    - 叶节点：类型嵌入 + 窗口/常数特征
    - 内部节点：类型特征 + 聚合后的子表示 → MLP
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        type_embed_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.type_embed_dim = type_embed_dim

        members = list(NodeType)
        self._type_to_idx = {t: i for i, t in enumerate(members)}
        self.num_types = len(members)

        self.type_emb = nn.Embedding(self.num_types, type_embed_dim)
        self.window_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, type_embed_dim),
        )
        self.const_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, type_embed_dim),
        )

        leaf_in = type_embed_dim * 2
        self.leaf_mlp = nn.Sequential(
            nn.Linear(leaf_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.internal_mlp = nn.Sequential(
            nn.Linear(type_embed_dim * 2 + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # 有序二元（Sub/Div）：子 hidden 按顺序拼接
        self.ordered_binary_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self._out_norm = nn.LayerNorm(hidden_dim)

    def _type_idx(self, nt: NodeType) -> torch.Tensor:
        idx = self._type_to_idx[nt]
        return torch.tensor(idx, dtype=torch.long, device=self.type_emb.weight.device)

    def _type_feature(self, node: "ExprNode") -> torch.Tensor:
        """节点类型 + 窗口/常数辅助向量，拼成 [2 * type_embed_dim]"""
        e = self.type_emb(self._type_idx(node.node_type))
        if node.window is not None:
            w = torch.tensor(
                [[math.log1p(float(node.window)) / 4.0]],
                device=e.device,
                dtype=torch.float32,
            )
            extra = self.window_mlp(w).squeeze(0)
        elif node.node_type == NodeType.CONSTANT and node.const_value is not None:
            c = torch.tensor(
                [[float(node.const_value) / 10.0]],
                device=e.device,
                dtype=torch.float32,
            ).clamp(-3.0, 3.0)
            extra = self.const_mlp(c).squeeze(0)
        else:
            extra = torch.zeros(self.type_embed_dim, device=e.device, dtype=e.dtype)
        return torch.cat([e, extra], dim=-1)

    def _aggregate_children(self, node: "ExprNode", child_hs: List[torch.Tensor]) -> torch.Tensor:
        if not child_hs:
            return torch.zeros(self.hidden_dim, device=self.type_emb.weight.device)
        if len(child_hs) == 1:
            return child_hs[0]

        nt = node.node_type
        if nt in _SYMMETRIC_BINARY or nt in _PAIRED_TS:
            return torch.stack(child_hs, dim=0).mean(dim=0)
        if nt in (NodeType.SUB, NodeType.DIV):
            return self.ordered_binary_mlp(torch.cat([child_hs[0], child_hs[1]], dim=-1))
        return torch.stack(child_hs, dim=0).mean(dim=0)

    def forward_node(self, node: "ExprNode") -> torch.Tensor:
        pf = self._type_feature(node)
        if not node.children:
            h = self.leaf_mlp(pf)
            return h

        child_hs = [self.forward_node(c) for c in node.children]
        agg = self._aggregate_children(node, child_hs)
        x = torch.cat([pf, agg], dim=-1)
        h = self.internal_mlp(x)
        # 残差连接：子节点聚合信息直接加回，缓解深层梯度衰减
        return h + agg

    def forward_expr(self, expr: Optional["FactorExpression"]) -> torch.Tensor:
        """
        Returns:
            tensor [1, hidden_dim]
        """
        if expr is None or expr.root is None:
            z = torch.zeros(1, self.hidden_dim, device=self.type_emb.weight.device)
            return z
        h = self.forward_node(expr.root)
        h = self._out_norm(h)
        return h.unsqueeze(0)


def expression_to_prefix_tokens(expr: Optional["FactorExpression"]) -> List[str]:
    """便于调试/日志：当前 ASR 的前缀 token 列表。"""
    if expr is None or expr.root is None:
        return []
    return expr.root.to_prefix()
