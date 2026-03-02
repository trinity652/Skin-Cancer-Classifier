"""LIME (Local Interpretable Model-agnostic Explanations) for skin cancer models.

Generates superpixel-based explanations showing which image regions
most influenced the model's prediction.
"""

from typing import Optional

import numpy as np
import torch
from lime import lime_image


def explain_with_lime(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    preprocess_fn: callable,
    num_samples: int = 1000,
    top_labels: int = 3,
    hide_color: int = 0,
) -> lime_image.ImageExplanation:
    """Generate LIME explanation for a single image.

    Args:
        model: Trained classification model.
        image: Original image (H, W, 3) in uint8.
        device: Torch device.
        preprocess_fn: Function to preprocess image for model input.
        num_samples: Number of perturbed samples to generate.
        top_labels: Number of top classes to explain.
        hide_color: Color to fill hidden superpixels.

    Returns:
        LIME ImageExplanation object.
    """
    model.eval()

    def batch_predict(images: np.ndarray) -> np.ndarray:
        """Predict probabilities for a batch of perturbed images."""
        batch = []
        for img in images:
            preprocessed = preprocess_fn(image=img.astype(np.uint8))
            batch.append(preprocessed["image"])

        batch_tensor = torch.stack(batch).to(device)
        with torch.no_grad():
            logits = model(batch_tensor)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        image,
        batch_predict,
        top_labels=top_labels,
        hide_color=hide_color,
        num_samples=num_samples,
    )
    return explanation


def get_lime_mask(
    explanation: lime_image.ImageExplanation,
    label: int,
    num_features: int = 5,
    positive_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Get the LIME explanation mask for a specific class.

    Args:
        explanation: LIME ImageExplanation object.
        label: Class label to explain.
        num_features: Number of top features (superpixels) to show.
        positive_only: Whether to show only positive contributions.

    Returns:
        Tuple of (highlighted_image, mask).
    """
    image, mask = explanation.get_image_and_mask(
        label,
        positive_only=positive_only,
        num_features=num_features,
        hide_rest=False,
    )
    return image, mask
