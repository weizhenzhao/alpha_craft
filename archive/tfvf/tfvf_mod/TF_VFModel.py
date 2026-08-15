import torch
import torch.nn as nn
import math
import numpy as np
from Transformer import TransformerEncoderLayer


class TF_VFModel(nn.Module):
    def __init__(self, input_dim: int, d_model: int, n_heads: int, ff_dim: int):
        super().__init__()
        self.attn_layer1 = TransformerEncoderLayer(32, d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
        self.attn_layer2 = TransformerEncoderLayer(32, d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
        self.attn_layer3 = TransformerEncoderLayer(32, d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
        self.attn_layer4 = TransformerEncoderLayer(32, d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
        
        self.linear0 = nn.Linear(input_dim, 32)
        
        self.drop1 = nn.Dropout(0.1)
        self.linear1 = nn.Linear(32, 32)
        self.norm1 = nn.BatchNorm1d(32)
        self.relu1 =  nn.ReLU()
        
        self.drop3 = nn.Dropout(0.1)
        self.linear3 = nn.Linear(32, 32)
        self.norm3 = nn.BatchNorm1d(32)
        self.sig3 =  nn.ReLU()
        

        self.linear_out = nn.Linear(32, 1)


    def forward(self, x):
        x = self.linear0(x)
        x = self.attn_layer1(x)
        x = self.attn_layer2(x)
        x = self.attn_layer3(x)
        x = self.attn_layer4(x)

    

        x = x.mean(dim=-2)


        x = self.drop1(x)
        x = self.linear1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        
        x = self.drop3(x)
        x = self.linear3(x)
        x = self.norm3(x)
        x = self.sig3(x)

        x = self.linear_out(x)


        return x
