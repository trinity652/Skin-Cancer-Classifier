"""Grad-CAM and Grad-CAM++ visualization for model interpretability.

Generates heatmaps showing which regions of the input image most
influenced the model's prediction. Critical for clinical trust.

Reference: Fiaz et al. (2025) — Grad-CAM with U-Net + EfficientNet-B0
for clinical trust in skin lesion classification.
"""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def get_gradcam_heatmap(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    target_class: Optional[int] = None,
    use_gradcam_pp: bool = False,
) -> np.ndarray:
    """Generate Grad-CAM heatmap for a given input.

    Args:
        model: Trained classification model.
        input_tensor: Preprocessed input tensor (1, 3, H, W).
        target_layer: The convolutional layer to hook into.
        target_class: Target class index. None = predicted class.
        use_gradcam_pp: Whether to use Grad-CAM++ instead of Grad-CAM.

    Returns:
        Heatmap array of shape (H, W) with values in [0, 1].
    """
    cam_class = GradCAMPlusPlus if use_gradcam_pp else GradCAM

    targets = None
    if target_class is not None:
        targets = [ClassifierOutputTarget(target_class)]

    cam = cam_class(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    return grayscale_cam[0]


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on the original image.

    Args:
        image: Original image (H, W, 3) in [0, 255] uint8 or [0, 1] float.
        heatmap: Grad-CAM heatmap (H, W) in [0, 1].
        alpha: Blending factor for overlay.
        colormap: OpenCV colormap to apply.

    Returns:
        Overlaid image in uint8.
    """
    if image.dtype != np.float32:
        image_float = image.astype(np.float32) / 255.0
    else:
        image_float = image

    visualization = show_cam_on_image(image_float, heatmap, use_rgb=True)
    return visualization


def get_target_layer(model: torch.nn.Module, backbone_type: str = "cnn") -> torch.nn.Module:
    """Automatically find the best target layer for Grad-CAM.

    Args:
        model: The classification model.
        backbone_type: 'cnn' or 'transformer'.

    Returns:
        The target layer module.
    """
    # For hybrid models, get the CNN backbone's last conv layer
    if hasattr(model, "cnn") and backbone_type == "cnn":
        backbone = model.cnn.model
    elif hasattr(model, "transformer") and backbone_type == "transformer":
        backbone = model.transformer.model
    elif hasattr(model, "backbone"):
        backbone = model.backbone.model
    else:
        backbone = model

    # Try common layer locations
    for attr in ["layer4", "features", "stages", "blocks", "layers"]:
        if hasattr(backbone, attr):
            layers = getattr(backbone, attr)
            if hasattr(layers, "__getitem__"):
                return layers[-1]
            return layers

    # Fallback: return the second to last module
    children = list(backbone.children())
    if children:
        return children[-2]

    raise ValueError("Could not automatically find target layer for Grad-CAM")
