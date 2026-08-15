import torch
import torch.nn as nn

from spearman_loss import spearman_corr_loss



class RankLoss(nn.Module):
    """
    基于 Spearman 秩相关的可微损失
    输入: y_pred (B, 1), y_true (B, 1)
    输出: scalar 损失，最小化即最大化预测与真实收益的排序相关性
    """

    def __init__(self, temperature: float = 1.0, mse_weight: float = 1.0, **kwargs):
        super().__init__()
        self.temperature = temperature
        self.mse_weight = mse_weight

    def forward(self, y_pred: torch.Tensor, ratio_gt_none: torch.Tensor) -> torch.Tensor:
        return self.mse_weight * spearman_corr_loss(ratio_gt_none, y_pred, temperature=0.1)

