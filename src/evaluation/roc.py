"""ROC and Precision-Recall curve visualization."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: Optional[list[str]] = None,
    title: str = "ROC Curves (One-vs-Rest)",
    save_path: Optional[str] = None,
) -> dict[str, float]:
    """Plot per-class ROC curves on a single plot.

    Args:
        y_true: Ground truth labels (integer encoded).
        y_proba: Predicted probabilities of shape (N, num_classes).
        class_names: Class name strings.
        title: Plot title.
        save_path: Path to save the figure.

    Returns:
        Dictionary of per-class AUC values.
    """
    num_classes = y_proba.shape[1]
    y_bin = label_binarize(y_true, classes=range(num_classes))

    fig, ax = plt.subplots(figsize=(10, 8))
    auc_scores = {}
    colors = plt.cm.Set1(np.linspace(0, 1, num_classes))

    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        name = class_names[i] if class_names else f"Class {i}"
        auc_scores[name] = roc_auc
        ax.plot(fpr, tpr, color=colors[i], lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return auc_scores


def plot_precision_recall_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: Optional[list[str]] = None,
    title: str = "Precision-Recall Curves",
    save_path: Optional[str] = None,
) -> dict[str, float]:
    """Plot per-class precision-recall curves.

    Args:
        y_true: Ground truth labels.
        y_proba: Predicted probabilities.
        class_names: Class name strings.
        title: Plot title.
        save_path: Path to save the figure.

    Returns:
        Dictionary of per-class AUPRC values.
    """
    num_classes = y_proba.shape[1]
    y_bin = label_binarize(y_true, classes=range(num_classes))

    fig, ax = plt.subplots(figsize=(10, 8))
    auprc_scores = {}
    colors = plt.cm.Set1(np.linspace(0, 1, num_classes))

    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        ap = auc(recall, precision)
        name = class_names[i] if class_names else f"Class {i}"
        auprc_scores[name] = ap
        ax.plot(recall, precision, color=colors[i], lw=2, label=f"{name} (AP = {ap:.3f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return auprc_scores
