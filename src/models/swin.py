"""Swin Transformer V2 backbone for skin lesion feature extraction."""

import timm
import torch
import torch.nn as nn


class SwinBackbone(nn.Module):
    """Swin Transformer V2 backbone with shifted-window attention.

    Swin Transformer's hierarchical structure and shifted-window attention
    mechanism provides efficient multi-scale feature extraction. It captures
    both local details and global context in dermoscopic images.
    """

    VARIANTS = {
        "swin_v2_s": ("swinv2_small_window8_256", 768),
        "swin_v2_b": ("swinv2_base_window8_256", 1024),
        "swin_v2_t": ("swinv2_tiny_window8_256", 768),
        "swin_s": ("swin_small_patch4_window7_224", 768),
        "swin_b": ("swin_base_patch4_window7_224", 1024),
    }

    def __init__(
        self,
        variant: str = "swin_v2_s",
        pretrained: bool = True,
        freeze_layers: int = 0,
    ):
        """Initialize Swin Transformer backbone.

        Args:
            variant: Model variant name.
            pretrained: Whether to load pretrained weights.
            freeze_layers: Number of initial stages to freeze.
        """
        super().__init__()

        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant: {variant}. Choose from {list(self.VARIANTS.keys())}")

        model_name, self.feature_dim = self.VARIANTS[variant]
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        if freeze_layers > 0:
            self._freeze_stages(freeze_layers)

    def _freeze_stages(self, n_stages: int) -> None:
        """Freeze the first n stages of Swin Transformer."""
        if hasattr(self.model, "layers"):
            for i, layer in enumerate(self.model.layers[:n_stages]):
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the final stage.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Feature tensor of shape (B, feature_dim).
        """
        return self.model(x)

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = True

    def unfreeze_last_n_stages(self, n: int) -> None:
        """Unfreeze the last n stages."""
        if hasattr(self.model, "layers"):
            for layer in self.model.layers[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True
