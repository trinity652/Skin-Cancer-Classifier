"""Comprehensive evaluation metrics for skin cancer classification."""

from typing import Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[list[str]] = None,
) -> dict:
    """Compute comprehensive classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        y_proba: Predicted class probabilities (required for AUROC/AUPRC).
        class_names: Optional class name strings.

    Returns:
        Dictionary with all computed metrics.
    """
    metrics = {}

    # Overall metrics
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    metrics["precision_macro"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["recall_macro"] = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # Per-class metrics
    num_classes = len(np.unique(y_true))
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)

    for i in range(len(per_class_f1)):
        name = class_names[i] if class_names else str(i)
        metrics[f"{name}_f1"] = per_class_f1[i]
        metrics[f"{name}_precision"] = per_class_precision[i]
        metrics[f"{name}_recall"] = per_class_recall[i]

    # Sensitivity and specificity per class
    for cls in range(num_classes):
        name = class_names[cls] if class_names else str(cls)
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        tn = np.sum((y_true != cls) & (y_pred != cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))

        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        metrics[f"{name}_sensitivity"] = sensitivity
        metrics[f"{name}_specificity"] = specificity

    # AUROC (requires probabilities)
    if y_proba is not None:
        try:
            metrics["auroc_macro"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
            metrics["auroc_weighted"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="weighted"
            )
        except ValueError:
            metrics["auroc_macro"] = 0.0
            metrics["auroc_weighted"] = 0.0

    return metrics


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list[str]] = None,
) -> str:
    """Generate a formatted classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: Optional class name strings.

    Returns:
        Formatted classification report string.
    """
    return classification_report(y_true, y_pred, target_names=class_names, zero_division=0)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: Optional[list[str]] = None,
) -> dict:
    """Evaluate a model on a dataloader.

    Args:
        model: Trained model.
        dataloader: DataLoader for evaluation.
        device: Device to run evaluation on.
        class_names: Optional class names.

    Returns:
        Dictionary with all metrics.
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_proba = np.array(all_probs)

    return compute_all_metrics(y_true, y_pred, y_proba, class_names)
