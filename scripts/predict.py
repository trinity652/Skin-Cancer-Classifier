"""Single image prediction script."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.augmentation import get_val_transforms
from src.preprocessing.normalization import preprocess_image


def main():
    parser = argparse.ArgumentParser(description="Predict skin lesion class for a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file")
    parser.add_argument("--preprocess", action="store_true", help="Apply preprocessing (hair removal, etc.)")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM visualization")
    parser.add_argument("--output", type=str, default=None, help="Output path for visualization")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    from scripts.evaluate import load_model
    model = load_model(args.checkpoint, config)
    model = model.to(device)
    model.eval()

    # Load and preprocess image
    image = cv2.imread(args.image)
    if image is None:
        logger.error("Could not load image: {}", args.image)
        sys.exit(1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if args.preprocess:
        image_bgr = preprocess_image(image)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Transform
    image_size = config["data"].get("image_size", 224)
    transform = get_val_transforms(image_size)
    transformed = transform(image=image_rgb)
    input_tensor = transformed["image"].unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    class_names = config.get("class_names", [f"Class {i}" for i in range(probs.shape[0])])
    class_full_names = config.get("class_full_names", class_names)

    pred_idx = torch.argmax(probs).item()
    pred_prob = probs[pred_idx].item()

    logger.info("=== Prediction Results ===")
    logger.info("Image: {}", args.image)
    logger.info("Predicted class: {} ({})", class_names[pred_idx], class_full_names[pred_idx])
    logger.info("Confidence: {:.2f}%", pred_prob * 100)
    logger.info("")
    logger.info("All class probabilities:")
    for i, (name, full_name) in enumerate(zip(class_names, class_full_names)):
        bar = "#" * int(probs[i].item() * 50)
        logger.info("  {} ({:>25}): {:.4f} {}", name, full_name, probs[i].item(), bar)

    # Risk assessment
    mel_prob = probs[class_names.index("MEL")].item() if "MEL" in class_names else 0
    bcc_prob = probs[class_names.index("BCC")].item() if "BCC" in class_names else 0
    akiec_prob = probs[class_names.index("AKIEC")].item() if "AKIEC" in class_names else 0
    high_risk_prob = mel_prob + bcc_prob + akiec_prob

    logger.info("")
    if high_risk_prob > 0.5:
        logger.warning("RISK: HIGH — Please consult a dermatologist immediately.")
    elif high_risk_prob > 0.2:
        logger.warning("RISK: MODERATE — Consider scheduling a dermatologist appointment.")
    else:
        logger.info("RISK: LOW — Appears benign, but regular skin checks are recommended.")

    logger.info("")
    logger.info("DISCLAIMER: This tool is for educational/research purposes only.")
    logger.info("It is NOT a substitute for professional medical diagnosis.")

    # Grad-CAM visualization
    if args.gradcam:
        from src.explainability.gradcam import get_gradcam_heatmap, get_target_layer, overlay_heatmap

        target_layer = get_target_layer(model)
        heatmap = get_gradcam_heatmap(model, input_tensor, target_layer, target_class=pred_idx)

        image_resized = cv2.resize(image_rgb, (image_size, image_size))
        image_float = image_resized.astype(np.float32) / 255.0
        visualization = overlay_heatmap(image_float, heatmap)

        output_path = args.output or f"gradcam_{Path(args.image).stem}.png"
        cv2.imwrite(output_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
        logger.info("Grad-CAM saved to {}", output_path)


if __name__ == "__main__":
    main()
