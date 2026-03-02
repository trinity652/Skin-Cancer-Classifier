"""EfficientNetV2 backbone for skin lesion feature extraction."""

import timm
import torch
import torch.nn as nn


class EfficientNetBackbone(nn.Module):
    """EfficientNetV2-S/M backbone with configurable feature extraction.

    EfficientNetV2 provides an excellent accuracy/efficiency tradeoff for
    medical image classification. Achieves ~87-94% on HAM10000 with
    proper training (Ali et al., 2022).
    """

    VARIANTS = {
        "efficientnetv2_s": ("tf_efficientnetv2_s", 1280),
        "efficientnetv2_m": ("tf_efficientnetv2_m", 1280),
        "efficientnet_b4": ("efficientnet_b4", 1792),
    }

    def __init__(
        self,
        variant: str = "efficientnetv2_s",
        pretrained: bool = True,
        freeze_layers: int = 0,
    ):
        """Initialize EfficientNet backbone.

        Args:
            variant: Model variant name (see VARIANTS).
            pretrained: Whether to load ImageNet pretrained weights.
            freeze_layers: Number of initial blocks to freeze (0 = none).
        """
        super().__init__()

        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant: {variant}. Choose from {list(self.VARIANTS.keys())}")

        model_name, self.feature_dim = self.VARIANTS[variant]
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)

    def _freeze_layers(self, n_blocks: int) -> None:
        """Freeze the first n blocks of the network."""
        children = list(self.model.children())
        for i, child in enumerate(children[:n_blocks]):
            for param in child.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from input images.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Feature tensor of shape (B, feature_dim).
        """
        return self.model(x)

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.model.parameters():
            param.requires_grad = True

    def unfreeze_last_n_blocks(self, n: int) -> None:
        """Unfreeze the last n blocks for gradual unfreezing."""
        children = list(self.model.children())
        for child in children[-n:]:
            for param in child.parameters():
                param.requires_grad = True
