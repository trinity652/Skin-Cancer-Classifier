"""U-Net based lesion segmentation for skin cancer images."""

import numpy as np
import torch
import torch.nn as nn


class LesionSegmentationModel(nn.Module):
    """Lightweight U-Net for binary lesion segmentation.

    Uses a pretrained ResNet34 encoder via segmentation_models_pytorch
    for efficient transfer learning. Produces binary masks that isolate
    the skin lesion from background, improving downstream classification.
    """

    def __init__(self, encoder_name: str = "resnet34", pretrained: bool = True):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
            activation=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits."""
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Predict binary segmentation mask.

        Args:
            x: Input tensor of shape (B, 3, H, W).
            threshold: Probability threshold for binary mask.

        Returns:
            Binary mask tensor of shape (B, 1, H, W).
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            return (probs > threshold).float()


def apply_segmentation_mask(
    image: np.ndarray,
    mask: np.ndarray,
    background_value: int = 0,
) -> np.ndarray:
    """Apply binary mask to an image, zeroing out background.

    Args:
        image: Input image (H, W, 3).
        mask: Binary mask (H, W) with 1 for lesion, 0 for background.
        background_value: Value to fill background pixels.

    Returns:
        Masked image with only the lesion region preserved.
    """
    if mask.ndim == 2:
        mask = mask[:, :, np.newaxis]

    result = image.copy()
    result[mask.squeeze() == 0] = background_value
    return result


def crop_to_lesion(
    image: np.ndarray,
    mask: np.ndarray,
    padding: int = 16,
) -> np.ndarray:
    """Crop image to the bounding box of the lesion with padding.

    Args:
        image: Input image (H, W, 3).
        mask: Binary mask (H, W).
        padding: Pixels of padding around the bounding box.

    Returns:
        Cropped image containing the lesion with padding.
    """
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return image

    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()

    h, w = image.shape[:2]
    y_min = max(0, y_min - padding)
    y_max = min(h, y_max + padding)
    x_min = max(0, x_min - padding)
    x_max = min(w, x_max + padding)

    return image[y_min:y_max, x_min:x_max]
