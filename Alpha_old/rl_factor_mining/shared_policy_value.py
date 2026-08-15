#!/usr/bin/env python3
"""
共享主干 + 策略头 / 价值头（与 AlphaCFG 代码库结构对齐）。

AlphaCFG（CFG-Sem-k/networks）：
- PolicyNetwork：feature 后接 hidden_layer1(embed→64)、hidden_layer2(64→embed)，再接各类 head。
- ValueNetwork：feature 后接 value_head：Linear(embed,64)→ReLU→Linear(64,64)→ReLU→Linear(64,1)。

本模块将「feature」换为 ASR 编码器输出的定长向量；**共享** Policy 前两层全连接（embed→64→embed），
再分岔为：
- policy_head：Linear(embed, action_dim)（本项目动作为扁平 24 类，非官方多 category head）
- value_head：与官方 ValueNetwork 相同结构的 MLP → 标量 V(s)
"""

import torch
import torch.nn as nn


class SharedPolicyValueNet(nn.Module):
    """
    共享 trunk：Linear(D,64) → ReLU → Linear(64,D) → ReLU → Dropout（对齐 AlphaCFG policy_.py 前两层）
    policy_head：Linear(D, action_dim)
    value_head：Linear(D,64)→ReLU→Linear(64,64)→ReLU→Linear(64,1)（对齐 AlphaCFG value_.py）
    """

    def __init__(
        self,
        embed_dim: int = 128,
        action_dim: int = 24,
        trunk_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim

        # 与 policy_.py：hidden_layer1( embed_dim, 64 ), hidden_layer2( 64, embed_dim )
        self.shared_trunk = nn.Sequential(
            nn.Linear(embed_dim, trunk_hidden),
            nn.ReLU(),
            nn.Linear(trunk_hidden, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.policy_head = nn.Linear(embed_dim, action_dim)

        # 与 value_.py：value_head 三段全连接
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, embed_dim]，来自 ASR 编码器
        Returns:
            logits: [B, action_dim], value: [B]
        """
        z = self.shared_trunk(x)
        logits = self.policy_head(z)
        value = self.value_head(z).squeeze(-1)
        return logits, value

    def forward_policy_only(self, x: torch.Tensor) -> torch.Tensor:
        z = self.shared_trunk(x)
        return self.policy_head(z)

    def forward_value_only(self, x: torch.Tensor) -> torch.Tensor:
        z = self.shared_trunk(x)
        return self.value_head(z).squeeze(-1)

    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward_policy_only(x)
        return torch.softmax(logits, dim=-1)

    def get_action(self, x: torch.Tensor):
        probs = self.get_action_probs(x)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob, probs
