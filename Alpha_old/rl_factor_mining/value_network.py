#!/usr/bin/env python3
"""价值网络 - 估计状态价值 V(s)，用于计算优势函数（带残差连接 + 合理初始化）"""

import torch
import torch.nn as nn


class ValueNetwork(nn.Module):
    """价值网络 - 估计状态价值 V(s)，用于计算优势函数（带残差连接 + 合理初始化）"""
    
    def __init__(self, state_dim: int = 33, hidden_dim: int = 128):
        super().__init__()
        
        # 输入投影层
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        
        # 残差块层（维度一致，便于残差连接）
        self.res_block1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_block3 = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出层（状态价值是标量）
        self.output = nn.Linear(hidden_dim, 1)
        
        # LayerNorm 用于稳定残差学习
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        
        self.dropout = nn.Dropout(0.2)
        
        # 参数初始化
        self._init_weights()
        
    def _init_weights(self):
        """
        网络参数初始化策略（与 PolicyNetwork 保持一致）：
        1. 线性层使用 Kaiming 初始化（适配 ReLU 激活）
        2. LayerNorm 初始化为标准状态（gamma=1, beta=0）
        3. 输出层使用较小增益，避免初始价值估计偏差过大
        """
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name == 'output':
                    # 输出层：较小增益，避免初始价值估计偏差过大
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu', a=0.1)
                else:
                    # 隐藏层：标准 Kaiming 初始化
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                
                # Bias 初始化为 0
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            
            elif isinstance(module, nn.LayerNorm):
                # LayerNorm: weight 初始化为 1，bias 初始化为 0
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
        
        # 输出状态价值
        value = self.output(x)
        return value.squeeze(-1)
