"""PyTorch Lightning training module for skin cancer classification."""

from typing import Any, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics

from src.models.hybrid_model import SingleBackboneClassifier, SkinCancerHybridClassifier
from src.training.losses import CombinedLoss, FocalLoss
from src.training.schedulers import build_optimizer, build_scheduler


class SkinCancerModule(pl.LightningModule):
    """PyTorch Lightning module for training skin cancer classifiers.

    Supports 3-phase transfer learning:
    - Phase 1: Freeze backbones, train fusion + classifier (5 epochs)
    - Phase 2: Unfreeze last 3 blocks of each backbone (15 epochs)
    - Phase 3: Full fine-tuning with lower LR (10 epochs)
    """

    def __init__(self, config: dict):
        """Initialize training module.

        Args:
            config: Configuration dictionary with model, training, and data settings.
        """
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config

        # Build model
        model_cfg = config["model"]
        if model_cfg["architecture"] == "hybrid_fusion":
            self.model = SkinCancerHybridClassifier(
                cnn_backbone=model_cfg.get("cnn_backbone", "efficientnetv2_s"),
                transformer_backbone=model_cfg.get("transformer_backbone", "swin_v2_s"),
                fusion_dim=model_cfg.get("fusion_dim", 512),
                num_classes=model_cfg.get("num_classes", 7),
                dropout=model_cfg.get("dropout", 0.3),
                pretrained=model_cfg.get("pretrained", True),
            )
        else:
            backbone = model_cfg.get("cnn_backbone") or model_cfg.get("transformer_backbone")
            self.model = SingleBackboneClassifier(
                backbone_name=backbone,
                num_classes=model_cfg.get("num_classes", 7),
                dropout=model_cfg.get("dropout", 0.3),
                pretrained=model_cfg.get("pretrained", True),
            )

        # Build loss
        train_cfg = config["training"]
        self.criterion = CombinedLoss(
            focal_gamma=train_cfg.get("focal_loss_gamma", 2.0),
            smoothing=train_cfg.get("label_smoothing", 0.1),
        )

        # Metrics
        num_classes = model_cfg.get("num_classes", 7)
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_auroc = torchmetrics.AUROC(task="multiclass", num_classes=num_classes)
        self.val_f1 = torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average="macro")

        # Phase tracking for multi-phase training
        self.current_phase = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)

        preds = torch.argmax(logits, dim=1)
        self.train_acc(preds, labels)

        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", self.train_acc, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)

        preds = torch.argmax(logits, dim=1)
        probs = torch.softmax(logits, dim=1)

        self.val_acc(preds, labels)
        self.val_auroc(probs, labels)
        self.val_f1(preds, labels)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.val_acc, prog_bar=True, on_epoch=True, on_step=False)
        self.log("val_auroc", self.val_auroc, prog_bar=True, on_epoch=True, on_step=False)
        self.log("val_f1", self.val_f1, prog_bar=True, on_epoch=True, on_step=False)

    def on_train_epoch_start(self) -> None:
        """Handle multi-phase transfer learning."""
        if not isinstance(self.model, SkinCancerHybridClassifier):
            return

        epoch = self.current_epoch
        train_cfg = self.config["training"]

        phase1_end = 5
        phase2_end = phase1_end + 15

        if epoch == 0 and self.current_phase == 1:
            self.model.freeze_backbones()
            self.log("phase", 1.0)
        elif epoch == phase1_end and self.current_phase == 1:
            self.model.unfreeze_last_blocks(3)
            self.current_phase = 2
            self.log("phase", 2.0)
        elif epoch == phase2_end and self.current_phase == 2:
            self.model.unfreeze_all()
            self.current_phase = 3
            self.log("phase", 3.0)

    def configure_optimizers(self) -> dict:
        train_cfg = self.config["training"]

        optimizer = build_optimizer(
            self.model,
            optimizer_name=train_cfg.get("optimizer", "adamw"),
            learning_rate=train_cfg.get("learning_rate", 1e-4),
            weight_decay=train_cfg.get("weight_decay", 0.01),
        )

        scheduler = build_scheduler(
            optimizer,
            scheduler_name=train_cfg.get("scheduler", "cosine_warmup"),
            max_epochs=train_cfg.get("max_epochs", 30),
            warmup_epochs=train_cfg.get("warmup_epochs", 5),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


class SkinCancerDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for skin cancer datasets."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: Optional[str] = None) -> None:
        from src.data.augmentation import get_train_transforms, get_val_transforms
        from src.data.dataset import SkinLesionDataset

        data_cfg = self.config["data"]
        image_size = data_cfg.get("image_size", 224)
        data_dir = data_cfg.get("data_dir", "./data")

        train_transform = get_train_transforms(image_size)
        val_transform = get_val_transforms(image_size)

        if stage == "fit" or stage is None:
            self.train_dataset = SkinLesionDataset(
                data_dir=f"{data_dir}/train",
                transform=train_transform,
            )
            self.val_dataset = SkinLesionDataset(
                data_dir=f"{data_dir}/val",
                transform=val_transform,
            )

        if stage == "test" or stage is None:
            self.test_dataset = SkinLesionDataset(
                data_dir=f"{data_dir}/test",
                transform=val_transform,
            )

    def train_dataloader(self):
        from src.data.sampler import get_weighted_sampler

        data_cfg = self.config["data"]
        num_classes = self.config["model"].get("num_classes", 7)

        labels = self.train_dataset.get_labels()
        sampler = get_weighted_sampler(labels, num_classes)

        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=data_cfg.get("batch_size", 32),
            sampler=sampler,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=data_cfg.get("pin_memory", True),
        )

    def val_dataloader(self):
        data_cfg = self.config["data"]
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=data_cfg.get("batch_size", 32),
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=data_cfg.get("pin_memory", True),
        )

    def test_dataloader(self):
        data_cfg = self.config["data"]
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=data_cfg.get("batch_size", 32),
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=data_cfg.get("pin_memory", True),
        )
