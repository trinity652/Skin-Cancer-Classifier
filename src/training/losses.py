"""Custom loss functions for skin cancer classification.

Implements focal loss and label smoothing to handle class imbalance
and prevent overconfident predictions on the severely imbalanced
HAM10000 dataset.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance.

    Down-weights well-classified examples and focuses training on
    hard, misclassified samples. Critical for HAM10000 where NV class
    (6705 samples) dominates over DF (115 samples).

    Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """Initialize FocalLoss.

        Args:
            gamma: Focusing parameter. Higher values focus more on hard examples.
                gamma=0 is equivalent to cross-entropy. gamma=2.0 is a good default.
            alpha: Per-class weights tensor of shape (num_classes,).
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs: Raw logits of shape (B, C).
            targets: Class indices of shape (B,).

        Returns:
            Focal loss value.
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)  # p_t = probability of correct class
        focal_weight = (1.0 - pt) ** self.gamma

        loss = focal_weight * ce_loss

        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            alpha_t = alpha[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing.

    Prevents the model from becoming overconfident by distributing
    a small amount of probability mass to non-target classes.
    """

    def __init__(self, smoothing: float = 0.1, reduction: str = "mean"):
        """Initialize label smoothing loss.

        Args:
            smoothing: Label smoothing factor (0.0 = no smoothing).
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute label-smoothed cross-entropy.

        Args:
            inputs: Raw logits of shape (B, C).
            targets: Class indices of shape (B,).

        Returns:
            Label-smoothed loss value.
        """
        num_classes = inputs.size(-1)
        log_probs = F.log_softmax(inputs, dim=-1)

        # Create smoothed target distribution
        with torch.no_grad():
            targets_one_hot = torch.zeros_like(log_probs)
            targets_one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
            targets_smooth = (
                targets_one_hot * (1.0 - self.smoothing)
                + self.smoothing / num_classes
            )

        loss = -(targets_smooth * log_probs).sum(dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class CombinedLoss(nn.Module):
    """Combined Focal Loss + Label Smoothing Cross-Entropy.

    Default mixture: 0.7 * FocalLoss + 0.3 * LabelSmoothingCE
    """

    def __init__(
        self,
        focal_gamma: float = 2.0,
        focal_alpha: Optional[torch.Tensor] = None,
        smoothing: float = 0.1,
        focal_weight: float = 0.7,
    ):
        super().__init__()
        self.focal = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.label_smooth = LabelSmoothingCrossEntropy(smoothing=smoothing)
        self.focal_weight = focal_weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal_loss = self.focal(inputs, targets)
        smooth_loss = self.label_smooth(inputs, targets)
        return self.focal_weight * focal_loss + (1 - self.focal_weight) * smooth_loss
