"""
基于 Spearman 秩相关的可微损失
使用 Sigmoid 软排序近似秩，计算预测与真实排序的 Pearson 相关作为损失
"""
import torch


def sigmoid_rank(vector: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    基于 Sigmoid 的软排序实现
    输入: vector: (n,) 或 (n, 1) 的张量
    输出: 近似的软排序秩, shape 与输入相同
    """
    if vector.dim() == 2:
        vector = vector.squeeze(-1)
    pairwise_diff = vector.unsqueeze(1) - vector.unsqueeze(0)
    soft_comparison = torch.sigmoid(pairwise_diff / temperature)
    ranks = torch.sum(soft_comparison, dim=1, keepdim=True)
    return ranks


def spearman_corr_loss(y_true: torch.Tensor, y_pred: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    基于 Spearman 秩相关的可微损失：最大化预测与真实排序的一致性
    输入: y_true: (B,) 或 (B, 1) 真实标签
          y_pred: (B,) 或 (B, 1) 模型预测
    输出: 损失值 (标量)，最小化即最大化 Spearman 相关
    """
    y_true = y_true.squeeze(-1)
    y_pred = y_pred.squeeze(-1)
    n = y_true.shape[0]
    if n < 2:
        return torch.tensor(0.0, device=y_true.device, dtype=y_true.dtype)
    y_true_norm = (y_true - y_true.mean()) / (y_true.std() + 1e-8)
    y_pred_norm = (y_pred - y_pred.mean()) / (y_pred.std() + 1e-8)
    rank_true = sigmoid_rank(y_true_norm, temperature=temperature)
    rank_pred = sigmoid_rank(y_pred_norm, temperature=temperature)
    cov = ((rank_true - rank_true.mean()) * (rank_pred - rank_pred.mean())).mean()
    std_true = rank_true.std() + 1e-8
    std_pred = rank_pred.std() + 1e-8
    pearson_corr = cov / (std_true * std_pred)
    return -pearson_corr
