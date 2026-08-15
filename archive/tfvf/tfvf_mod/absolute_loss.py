"""
备用损失函数：mean_abs_direct_loss（当前未调用，可替换 Rankloss2.RankLoss 使用）
符号一致性损失：鼓励 y_pred 与 y_true 同号，幅度由 |y_true| 加权
"""
import torch
import torch.nn as nn


class Binarize(torch.autograd.Function):
    """前向硬 sign，反向直通梯度"""

    @staticmethod
    def forward(ctx, x):
        x = x.sign()
        hard_sign = torch.where(x == 0, x.new_tensor(-1.0), x)
        return hard_sign

    @staticmethod
    def backward(ctx, g):
        return g


class MeanAbsDirectLoss(nn.Module):
    """
    mean_abs_direct_loss：符号一致性损失
    鼓励 y_pred 与 ratio_gt_none 同号，幅度由 |ratio_gt_none| 加权
    输入: y_pred (B, 1), ratio_gt_none (B, 1)
    输出: per-sample 损失 (B,)
    """

    def __init__(self, weight: float = 1.0, **kwargs):
        super().__init__()
        self.weight = weight

    def forward(self, y_pred: torch.Tensor, ratio_gt_none: torch.Tensor) -> torch.Tensor:
        y_pred = y_pred.squeeze(-1)
        ratio_gt_none = ratio_gt_none.squeeze(-1)
        diff = y_pred * ratio_gt_none
        diff_sign = Binarize.apply(diff)
        mean_abs_direct_loss = -diff_sign * ratio_gt_none.abs()
        return self.weight * mean_abs_direct_loss
