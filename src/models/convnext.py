"""ConvNeXtV2 backbone for skin lesion feature extraction."""

import timm
import torch
import torch.nn as nn


class ConvNeXtBackbone(nn.Module):
    """ConvNeXtV2 backbone with modernized CNN architecture.

    ConvNeXtV2 brings transformer-inspired design to CNNs, achieving
    excellent performance on medical imaging tasks. Ozdemir & Pacal (2025)
    reported 93.60% accuracy on ISIC using ConvNeXtV2 with focal self-attention.
    """

    VARIANTS = {
        "convnextv2_tiny": ("convnextv2_tiny", 768),
        "convnextv2_base": ("convnextv2_base", 1024),
        "convnext_base": ("convnext_base", 1024),
        "convnext_small": ("convnext_small", 768),
    }

    def __init__(
        self,
        variant: str = "convnextv2_base",
        pretrained: bool = True,
        freeze_layers: int = 0,
    ):
        """Initialize ConvNeXt backbone.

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
        """Freeze the first n stages of ConvNeXt."""
        if hasattr(self.model, "stages"):
            for i, stage in enumerate(self.model.stages[:n_stages]):
                for param in stage.parameters():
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
        """Unfreeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = True

    def unfreeze_last_n_stages(self, n: int) -> None:
        """Unfreeze the last n stages."""
        if hasattr(self.model, "stages"):
            for stage in self.model.stages[-n:]:
                for param in stage.parameters():
                    param.requires_grad = True
