import torch
import torch.nn as nn
import math



import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    """标准多头注意力，支持 mask"""
    def __init__(self,embed_dim:int, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        # assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = (d_model) // n_heads

        self.w_q = nn.Linear(embed_dim, d_model, bias=False)
        self.w_k = nn.Linear(embed_dim, d_model, bias=False)
        self.w_v = nn.Linear(embed_dim, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.w_q.weight)
        nn.init.xavier_uniform_(self.w_k.weight)
        nn.init.xavier_uniform_(self.w_v.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, x, mask=None):
        # x: (B, seq, d_model)
        # print("---------------MultiHeadAttention--------------")
        # print(x.size())
        B, seq,embed_dim = x.size()    #   16  44  40
        # print(B, seq, self.n_heads, self.d_k)   16 44 8 5*x=dmodel
        Q = self.w_q(x)

        # print(Q.shape)
        Q = Q.view(B, seq, self.n_heads, self.d_k).transpose(1, 2)


        K = self.w_k(x).view(B, seq, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(B, seq, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)

        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # (B, n_heads, seq, d_k)
        out = out.transpose(1, 2).contiguous().view(B, seq, -1)

        
        out = self.out_proj(out)

        return out

class PositionwiseFeedForward(nn.Module):
    def __init__(self, embed_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)

class TransformerEncoderLayer(nn.Module):
    def __init__(self,embed_dim:int, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.3):
        super().__init__()
        self.attn = MultiHeadAttention(embed_dim,d_model, n_heads, dropout)
        self.ff = PositionwiseFeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention + residual
        attn_out = self.attn(x, mask)
        attn_out = attn_out.squeeze(-1)


        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward + residual
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x