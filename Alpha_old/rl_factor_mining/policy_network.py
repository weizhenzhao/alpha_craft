#!/usr/bin/env python3
"""策略网络 - 输出动作概率（带残差连接 + 合理初始化，增强训练稳定性）"""

import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    """策略网络 - 输出动作概率（带残差连接 + 合理初始化，增强训练稳定性）"""
    
    def __init__(self, state_dim: int = 33, hidden_dim: int = 128, action_dim: int = 4):
        super().__init__()
        
        # 输入投影层（将输入维度映射到隐藏维度）
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        
        # 残差块层（维度一致，便于残差连接）
        self.res_block1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block3 = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出层
        self.output = nn.Linear(hidden_dim, action_dim)
        
        # LayerNorm 用于稳定残差学习
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        
        self.dropout = nn.Dropout(0.2)
        
        # 参数初始化
        self._init_weights()
        
    def _init_weights(self):
        """
        网络参数初始化策略（针对 ReLU + 残差连接优化）：
        1. 线性层使用 Kaiming 初始化（适配 ReLU 激活）
        2. LayerNorm 初始化为标准状态（gamma=1, beta=0）
        3. 输出层使用较小增益，避免初始 logits 过大
        """
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name == 'output':
                    # 输出层：使用较小增益，避免初始 logits 过大导致策略过于确定性
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu', a=0.1)
                else:
                    # 隐藏层：标准 Kaiming 初始化（a=sqrt(5) 约等于 2.236）
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                
                # Bias 初始化为 0
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            
            elif isinstance(module, nn.LayerNorm):
                # LayerNorm: weight 初始化为 1，bias 初始化为 0（标准配置）
                nn.init.constant_(module.weight, 1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        
    def forward(self, x):
        # 输入投影
        x = self.input_proj(x)
        
        # 残差块 1: x = relu(norm(x + res_block(x)))
        residual = x
        x = self.res_block1(x)
        x = self.dropout(x)
        x = self.norm1(x + residual)  # 残差连接 + LayerNorm
        x = torch.relu(x)
        
        # 残差块 2
        residual = x
        x = self.res_block2(x)
        x = self.dropout(x)
        x = self.norm2(x + residual)
        x = torch.relu(x)
        
        # 残差块 3
        residual = x
        x = self.res_block3(x)
        x = self.dropout(x)
        x = self.norm3(x + residual)
        x = torch.relu(x)
        
        # 输出 logits
        logits = self.output(x)
        return logits
    
    def get_action_probs(self, state):
        """获取动作概率分布"""
        logits = self.forward(state)
        probs = torch.softmax(logits, dim=-1)
        return probs
    
    def get_action(self, state):
        """根据策略采样动作"""
        probs = self.get_action_probs(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob, probs
