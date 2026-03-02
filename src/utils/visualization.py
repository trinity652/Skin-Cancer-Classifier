"""Visualization utilities for skin cancer classification."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def plot_training_history(
    train_losses: list,
    val_losses: list,
    train_accs: list,
    val_accs: list,
    save_path: Optional[str] = None,
) -> None:
    """Plot training and validation loss/accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, "b-", label="Training Loss")
    ax1.plot(epochs, val_losses, "r-", label="Validation Loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_accs, "b-", label="Training Accuracy")
    ax2.plot(epochs, val_accs, "r-", label="Validation Accuracy")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_class_distribution(
    labels: np.ndarray,
    class_names: list[str],
    title: str = "Class Distribution",
    save_path: Optional[str] = None,
) -> None:
    """Plot the distribution of classes in the dataset."""
    unique, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("husl", len(class_names))
    bars = ax.bar(range(len(class_names)), [counts[i] if i in unique else 0 for i in range(len(class_names))], color=colors)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Count")

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, str(count), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_sample_images(
    images: list[np.ndarray],
    labels: list[str],
    predictions: Optional[list[str]] = None,
    n_cols: int = 5,
    save_path: Optional[str] = None,
) -> None:
    """Plot a grid of sample images with labels and optional predictions."""
    n_images = len(images)
    n_rows = (n_images + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    axes = np.array(axes).flatten()

    for i in range(len(axes)):
        axes[i].axis("off")
        if i < n_images:
            img = images[i]
            if isinstance(img, torch.Tensor):
                img = img.permute(1, 2, 0).numpy()
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            axes[i].imshow(img)
            title = f"True: {labels[i]}"
            if predictions is not None:
                title += f"\nPred: {predictions[i]}"
                color = "green" if labels[i] == predictions[i] else "red"
                axes[i].set_title(title, fontsize=8, color=color)
            else:
                axes[i].set_title(title, fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
