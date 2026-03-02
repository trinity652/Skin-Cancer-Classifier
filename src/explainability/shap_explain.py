"""SHAP (SHapley Additive exPlanations) for skin cancer models.

Computes pixel-level feature importance using DeepExplainer,
showing how each region of the image contributes to the prediction.
"""

from typing import Optional

import numpy as np
import torch


def explain_with_shap(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    background: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Generate SHAP values for an input image.

    Args:
        model: Trained classification model.
        input_tensor: Preprocessed input (1, 3, H, W).
        background: Background samples for SHAP (N, 3, H, W).
        device: Torch device.

    Returns:
        SHAP values array of shape (1, C, 3, H, W) where C is num_classes.
    """
    import shap

    model.eval()
    input_tensor = input_tensor.to(device)
    background = background.to(device)

    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(input_tensor)

    return shap_values


def plot_shap_explanation(
    shap_values: np.ndarray,
    input_image: np.ndarray,
    class_names: Optional[list[str]] = None,
    target_class: Optional[int] = None,
    save_path: Optional[str] = None,
) -> None:
    """Plot SHAP explanation for an image prediction.

    Args:
        shap_values: SHAP values from explain_with_shap.
        input_image: Original image (H, W, 3) normalized to [0, 1].
        class_names: Class name strings.
        target_class: Specific class to visualize (None = all).
        save_path: Path to save the figure.
    """
    import shap

    if target_class is not None:
        sv = shap_values[target_class]
        labels = [class_names[target_class] if class_names else f"Class {target_class}"]
    else:
        sv = shap_values
        labels = class_names

    shap.image_plot(
        sv,
        input_image[np.newaxis, ...] if input_image.ndim == 3 else input_image,
        labels=labels,
        show=save_path is None,
    )

    if save_path:
        import matplotlib.pyplot as plt
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
