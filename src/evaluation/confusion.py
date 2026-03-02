"""Confusion matrix visualization for skin cancer classification."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list[str]] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (10, 8),
) -> np.ndarray:
    """Plot a confusion matrix with optional normalization.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: Class name strings for axis labels.
        normalize: Whether to normalize by true class counts.
        title: Plot title.
        save_path: Path to save the figure.
        figsize: Figure size (width, height).

    Returns:
        The confusion matrix array.
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm_display = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names or range(cm.shape[0]),
        yticklabels=class_names or range(cm.shape[0]),
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return cm
