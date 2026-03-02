"""Vision Transformer (ViT) backbone for skin lesion feature extraction."""

import timm
import torch
import torch.nn as nn


class ViTBackbone(nn.Module):
    """Vision Transformer backbone using [CLS] token features.

    ViTs capture long-range spatial dependencies in lesion images
    that CNNs may miss. SkinTrans achieved 94.3% on HAM10000.
    """

    VARIANTS = {
        "vit_base_patch16": ("vit_base_patch16_224", 768),
        "vit_base_patch32": ("vit_base_patch32_224", 768),
        "vit_large_patch16": ("vit_large_patch16_224", 1024),
        "vit_small_patch16": ("vit_small_patch16_224", 384),
    }

    def __init__(
        self,
        variant: str = "vit_base_patch16",
        pretrained: bool = True,
        freeze_layers: int = 0,
    ):
        """Initialize Vision Transformer backbone.

        Args:
            variant: Model variant name.
            pretrained: Whether to load pretrained weights.
            freeze_layers: Number of initial transformer blocks to freeze.
        """
        super().__init__()

        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant: {variant}. Choose from {list(self.VARIANTS.keys())}")

        model_name, self.feature_dim = self.VARIANTS[variant]
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        if freeze_layers > 0:
            self._freeze_blocks(freeze_layers)

    def _freeze_blocks(self, n_blocks: int) -> None:
        """Freeze the first n transformer blocks and patch embedding."""
        # Freeze patch embedding
        if hasattr(self.model, "patch_embed"):
            for param in self.model.patch_embed.parameters():
                param.requires_grad = False

        # Freeze transformer blocks
        if hasattr(self.model, "blocks"):
            for i, block in enumerate(self.model.blocks[:n_blocks]):
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract [CLS] token features.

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

    def unfreeze_last_n_blocks(self, n: int) -> None:
        """Unfreeze the last n transformer blocks."""
        if hasattr(self.model, "blocks"):
            for block in self.model.blocks[-n:]:
                for param in block.parameters():
                    param.requires_grad = True
