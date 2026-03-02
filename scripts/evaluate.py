"""Evaluation script for trained skin cancer classifier."""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.augmentation import get_val_transforms
from src.data.dataset import SkinLesionDataset
from src.evaluation.confusion import plot_confusion_matrix
from src.evaluation.metrics import compute_all_metrics, evaluate_model, get_classification_report
from src.evaluation.roc import plot_precision_recall_curves, plot_roc_curves
from src.models.hybrid_model import SingleBackboneClassifier, SkinCancerHybridClassifier
from src.utils.reproducibility import get_device


def load_model(checkpoint_path: str, config: dict) -> torch.nn.Module:
    """Load a trained model from checkpoint."""
    model_cfg = config["model"]

    if model_cfg["architecture"] == "hybrid_fusion":
        model = SkinCancerHybridClassifier(
            cnn_backbone=model_cfg.get("cnn_backbone", "efficientnetv2_s"),
            transformer_backbone=model_cfg.get("transformer_backbone", "swin_v2_s"),
            fusion_dim=model_cfg.get("fusion_dim", 512),
            num_classes=model_cfg.get("num_classes", 7),
            dropout=model_cfg.get("dropout", 0.3),
            pretrained=False,
        )
    else:
        backbone = model_cfg.get("cnn_backbone") or model_cfg.get("transformer_backbone")
        model = SingleBackboneClassifier(
            backbone_name=backbone,
            num_classes=model_cfg.get("num_classes", 7),
            dropout=model_cfg.get("dropout", 0.3),
            pretrained=False,
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "state_dict" in checkpoint:
        # PyTorch Lightning checkpoint
        state = {k.replace("model.", "", 1): v for k, v in checkpoint["state_dict"].items() if k.startswith("model.")}
        model.load_state_dict(state)
    else:
        model.load_state_dict(checkpoint)

    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate skin cancer classifier")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file")
    parser.add_argument("--data_dir", type=str, default=None, help="Test data directory")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = load_model(args.checkpoint, config)
    model = model.to(device)
    model.eval()
    logger.info("Loaded model from {}", args.checkpoint)

    # Load test data
    data_dir = args.data_dir or f"{config['data']['data_dir']}/test"
    image_size = config["data"].get("image_size", 224)
    transform = get_val_transforms(image_size)

    dataset = SkinLesionDataset(data_dir=data_dir, transform=transform)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    class_names = config.get("class_names", None)

    # Evaluate
    logger.info("Evaluating on {} samples...", len(dataset))
    metrics = evaluate_model(model, dataloader, device, class_names)

    # Print results
    logger.info("=== Evaluation Results ===")
    logger.info("Accuracy: {:.4f}", metrics["accuracy"])
    logger.info("F1 (macro): {:.4f}", metrics["f1_macro"])
    logger.info("AUROC (macro): {:.4f}", metrics.get("auroc_macro", 0.0))

    # Generate visualizations
    import numpy as np

    all_preds, all_labels, all_probs = [], [], []
    for images, labels in dataloader:
        images = images.to(device)
        with torch.no_grad():
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
        all_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_proba = np.array(all_probs)

    # Confusion matrix
    plot_confusion_matrix(
        y_true, y_pred, class_names=class_names,
        save_path=str(output_dir / "confusion_matrix.png"),
    )

    # ROC curves
    plot_roc_curves(
        y_true, y_proba, class_names=class_names,
        save_path=str(output_dir / "roc_curves.png"),
    )

    # PR curves
    plot_precision_recall_curves(
        y_true, y_proba, class_names=class_names,
        save_path=str(output_dir / "pr_curves.png"),
    )

    # Classification report
    report = get_classification_report(y_true, y_pred, class_names)
    logger.info("\n{}", report)

    report_path = output_dir / "classification_report.txt"
    report_path.write_text(report)

    logger.info("Results saved to {}", output_dir)


if __name__ == "__main__":
    main()
