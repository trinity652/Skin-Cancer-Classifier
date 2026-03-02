"""Learning rate schedulers for training skin cancer classifiers."""

import math

import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LambdaLR, _LRScheduler


class CosineWarmupScheduler(_LRScheduler):
    """Cosine annealing with linear warmup.

    Linearly increases learning rate from a small value to the base LR
    during warmup, then applies cosine annealing decay.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        min_lr: float = 1e-7,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / max(1, self.warmup_epochs)
            return [
                self.min_lr + alpha * (base_lr - self.min_lr)
                for base_lr in self.base_lrs
            ]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / max(
                1, self.max_epochs - self.warmup_epochs
            )
            return [
                self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    max_epochs: int,
    warmup_epochs: int = 5,
    **kwargs,
) -> _LRScheduler:
    """Build a learning rate scheduler by name.

    Args:
        optimizer: The optimizer to schedule.
        scheduler_name: Name of scheduler ('cosine_warmup', 'cosine_restart').
        max_epochs: Total number of training epochs.
        warmup_epochs: Number of warmup epochs.

    Returns:
        Configured LR scheduler.
    """
    if scheduler_name == "cosine_warmup":
        return CosineWarmupScheduler(
            optimizer,
            warmup_epochs=warmup_epochs,
            max_epochs=max_epochs,
            min_lr=kwargs.get("min_lr", 1e-7),
        )
    elif scheduler_name == "cosine_restart":
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=kwargs.get("T_0", 10),
            T_mult=kwargs.get("T_mult", 2),
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    **kwargs,
) -> torch.optim.Optimizer:
    """Build an optimizer by name.

    Args:
        model: The model whose parameters to optimize.
        optimizer_name: Name of optimizer ('adamw', 'adam', 'sgd').
        learning_rate: Base learning rate.
        weight_decay: Weight decay factor.

    Returns:
        Configured optimizer.
    """
    params = filter(lambda p: p.requires_grad, model.parameters())

    if optimizer_name == "adamw":
        return torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        return torch.optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        return torch.optim.SGD(
            params,
            lr=learning_rate,
            momentum=kwargs.get("momentum", 0.9),
            weight_decay=weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
