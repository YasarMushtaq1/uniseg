"""Segmentation losses."""

import torch
from torch import nn


class DiceBCELoss(nn.Module):
    """Soft Dice (squared denominator) + binary cross-entropy on mask logits."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0, smooth: float = 1e-5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def dice(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        dims = tuple(range(2, logits.ndim))
        intersection = (prob * target).sum(dims)
        denominator = (prob**2).sum(dims) + (target**2).sum(dims)
        return (1.0 - (2.0 * intersection + self.smooth) / (denominator + self.smooth)).mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        return self.dice_weight * self.dice(logits, target) + self.bce_weight * self.bce(logits, target)
