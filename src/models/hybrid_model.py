"""Hybrid CNN-Transformer model for skin cancer classification.

Assembles the dual-stream architecture with attention-based fusion.
Supports multiple backbone combinations and single-backbone modes.
"""

import torch
import torch.nn as nn

from src.models.convnext import ConvNeXtBackbone
from src.models.efficientnet import EfficientNetBackbone
from src.models.fusion import AttentionFusion
from src.models.swin import SwinBackbone
from src.models.vit import ViTBackbone


CNN_BACKBONES = {
    "efficientnetv2_s": (EfficientNetBackbone, "efficientnetv2_s"),
    "efficientnetv2_m": (EfficientNetBackbone, "efficientnetv2_m"),
    "efficientnet_b4": (EfficientNetBackbone, "efficientnet_b4"),
    "convnextv2_base": (ConvNeXtBackbone, "convnextv2_base"),
    "convnextv2_tiny": (ConvNeXtBackbone, "convnextv2_tiny"),
    "convnext_base": (ConvNeXtBackbone, "convnext_base"),
    "convnext_small": (ConvNeXtBackbone, "convnext_small"),
}

TRANSFORMER_BACKBONES = {
    "vit_base_patch16": (ViTBackbone, "vit_base_patch16"),
    "vit_base_patch32": (ViTBackbone, "vit_base_patch32"),
    "vit_large_patch16": (ViTBackbone, "vit_large_patch16"),
    "vit_small_patch16": (ViTBackbone, "vit_small_patch16"),
    "swin_v2_s": (SwinBackbone, "swin_v2_s"),
    "swin_v2_b": (SwinBackbone, "swin_v2_b"),
    "swin_v2_t": (SwinBackbone, "swin_v2_t"),
    "swin_s": (SwinBackbone, "swin_s"),
    "swin_b": (SwinBackbone, "swin_b"),
}


def build_cnn_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """Build a CNN backbone by name."""
    if name not in CNN_BACKBONES:
        raise ValueError(f"Unknown CNN backbone: {name}. Choose from {list(CNN_BACKBONES.keys())}")
    cls, variant = CNN_BACKBONES[name]
    return cls(variant=variant, pretrained=pretrained)


def build_transformer_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """Build a transformer backbone by name."""
    if name not in TRANSFORMER_BACKBONES:
        raise ValueError(
            f"Unknown transformer backbone: {name}. Choose from {list(TRANSFORMER_BACKBONES.keys())}"
        )
    cls, variant = TRANSFORMER_BACKBONES[name]
    return cls(variant=variant, pretrained=pretrained)


class SkinCancerHybridClassifier(nn.Module):
    """Hybrid CNN-Transformer classifier for skin cancer.

    Dual-stream architecture that extracts features using both a CNN
    backbone (EfficientNetV2 / ConvNeXtV2) and a Transformer backbone
    (ViT / Swin), then fuses them with learned attention mechanisms.

    Supported configurations:
    - "efficientnet_vit": EfficientNetV2-S + ViT-B/16
    - "convnext_swin": ConvNeXtV2-Base + Swin-V2-S
    - "efficientnet_swin": EfficientNetV2-S + Swin-V2-S (recommended)
    """

    def __init__(
        self,
        cnn_backbone: str = "efficientnetv2_s",
        transformer_backbone: str = "swin_v2_s",
        fusion_dim: int = 512,
        num_classes: int = 7,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()

        self.cnn = build_cnn_backbone(cnn_backbone, pretrained=pretrained)
        self.transformer = build_transformer_backbone(transformer_backbone, pretrained=pretrained)

        self.fusion = AttentionFusion(
            cnn_dim=self.cnn.feature_dim,
            transformer_dim=self.transformer.feature_dim,
            fusion_dim=fusion_dim,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the hybrid model.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Logits tensor of shape (B, num_classes).
        """
        cnn_features = self.cnn(x)
        transformer_features = self.transformer(x)
        fused = self.fusion(cnn_features, transformer_features)
        return self.classifier(fused)

    def get_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract intermediate features for visualization/analysis.

        Returns:
            Dictionary with 'cnn', 'transformer', and 'fused' features.
        """
        cnn_features = self.cnn(x)
        transformer_features = self.transformer(x)
        fused = self.fusion(cnn_features, transformer_features)
        return {
            "cnn": cnn_features,
            "transformer": transformer_features,
            "fused": fused,
        }

    def freeze_backbones(self) -> None:
        """Freeze both backbones (Phase 1: train fusion + classifier only)."""
        for param in self.cnn.parameters():
            param.requires_grad = False
        for param in self.transformer.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, n: int = 3) -> None:
        """Unfreeze last n blocks of each backbone (Phase 2)."""
        if hasattr(self.cnn, "unfreeze_last_n_blocks"):
            self.cnn.unfreeze_last_n_blocks(n)
        elif hasattr(self.cnn, "unfreeze_last_n_stages"):
            self.cnn.unfreeze_last_n_stages(n)
        if hasattr(self.transformer, "unfreeze_last_n_blocks"):
            self.transformer.unfreeze_last_n_blocks(n)
        elif hasattr(self.transformer, "unfreeze_last_n_stages"):
            self.transformer.unfreeze_last_n_stages(n)

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters (Phase 3: full fine-tuning)."""
        for param in self.parameters():
            param.requires_grad = True


class SingleBackboneClassifier(nn.Module):
    """Single-backbone classifier for comparison/ablation studies."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 7,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()

        if backbone_name in CNN_BACKBONES:
            self.backbone = build_cnn_backbone(backbone_name, pretrained=pretrained)
        elif backbone_name in TRANSFORMER_BACKBONES:
            self.backbone = build_transformer_backbone(backbone_name, pretrained=pretrained)
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.backbone.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)
