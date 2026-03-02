"""Training callbacks for monitoring and control."""

from pathlib import Path
from typing import Optional

import torch
from loguru import logger


class EarlyStopping:
    """Early stopping to prevent overfitting.

    Monitors a validation metric and stops training when it stops
    improving for a specified number of epochs (patience).
    """

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 1e-4,
        mode: str = "max",
    ):
        """Initialize early stopping.

        Args:
            patience: Number of epochs to wait for improvement.
            min_delta: Minimum change to qualify as improvement.
            mode: 'max' for metrics where higher is better (accuracy, AUROC),
                  'min' for metrics where lower is better (loss).
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Check if training should stop.

        Args:
            value: Current metric value.

        Returns:
            True if training should stop.
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "max":
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(
                    "Early stopping triggered after {} epochs without improvement",
                    self.patience,
                )

        return self.should_stop


class ModelCheckpoint:
    """Save model checkpoints during training.

    Saves the best model based on a monitored metric and optionally
    keeps the top-k checkpoints.
    """

    def __init__(
        self,
        save_dir: str = "checkpoints",
        filename_prefix: str = "model",
        monitor: str = "val_auroc",
        mode: str = "max",
        save_top_k: int = 3,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.filename_prefix = filename_prefix
        self.monitor = monitor
        self.mode = mode
        self.save_top_k = save_top_k
        self.best_value = None
        self.saved_checkpoints: list[tuple[float, Path]] = []

    def __call__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        value: float,
        extra_state: Optional[dict] = None,
    ) -> Optional[Path]:
        """Save checkpoint if metric improved.

        Args:
            model: Model to save.
            optimizer: Optimizer state to save.
            epoch: Current epoch number.
            value: Current metric value.
            extra_state: Additional state to include.

        Returns:
            Path to saved checkpoint, or None if not saved.
        """
        is_best = self.best_value is None
        if not is_best:
            if self.mode == "max":
                is_best = value > self.best_value
            else:
                is_best = value < self.best_value

        if is_best:
            self.best_value = value

        filepath = self.save_dir / f"{self.filename_prefix}_epoch{epoch}_{self.monitor}={value:.4f}.pth"

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            self.monitor: value,
        }
        if extra_state:
            state.update(extra_state)

        torch.save(state, filepath)
        self.saved_checkpoints.append((value, filepath))
        logger.info("Saved checkpoint: {} ({}={:.4f})", filepath.name, self.monitor, value)

        # Keep only top-k checkpoints
        if len(self.saved_checkpoints) > self.save_top_k:
            reverse = self.mode == "max"
            self.saved_checkpoints.sort(key=lambda x: x[0], reverse=reverse)
            while len(self.saved_checkpoints) > self.save_top_k:
                _, path = self.saved_checkpoints.pop()
                if path.exists():
                    path.unlink()
                    logger.debug("Removed old checkpoint: {}", path.name)

        if is_best:
            best_path = self.save_dir / f"{self.filename_prefix}_best.pth"
            torch.save(state, best_path)
            logger.info("New best model saved: {}={:.4f}", self.monitor, value)

        return filepath
