"""Gradio web interface for skin cancer classification.

Provides an interactive UI for uploading dermoscopic images and getting
classification results with confidence scores and Grad-CAM visualizations.

DISCLAIMER: This tool is for educational/research purposes only.
It is NOT a substitute for professional medical diagnosis.
"""

import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.augmentation import get_val_transforms
from src.preprocessing.hair_removal import remove_hair
from src.preprocessing.normalization import apply_clahe, shades_of_gray

# Global model and config
MODEL = None
CONFIG = None
DEVICE = None
TRANSFORM = None
CLASS_NAMES = None
CLASS_FULL_NAMES = None


def load_model_and_config(checkpoint_path: str, config_path: str = "configs/default.yaml"):
    """Load the model and configuration."""
    global MODEL, CONFIG, DEVICE, TRANSFORM, CLASS_NAMES, CLASS_FULL_NAMES

    with open(config_path) as f:
        CONFIG = yaml.safe_load(f)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CLASS_NAMES = CONFIG.get("class_names", [])
    CLASS_FULL_NAMES = CONFIG.get("class_full_names", CLASS_NAMES)

    image_size = CONFIG["data"].get("image_size", 224)
    TRANSFORM = get_val_transforms(image_size)

    if Path(checkpoint_path).exists():
        from scripts.evaluate import load_model
        MODEL = load_model(checkpoint_path, CONFIG)
        MODEL = MODEL.to(DEVICE)
        MODEL.eval()


def preprocess_image_for_display(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply preprocessing and return before/after images."""
    if image is None:
        return None, None

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Hair removal
    cleaned = remove_hair(image_bgr)

    # Color normalization
    normalized = shades_of_gray(cleaned)

    # CLAHE
    enhanced = apply_clahe(normalized)

    after = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    return image, after


def predict(image: np.ndarray) -> tuple[dict, str, np.ndarray | None]:
    """Run classification on an uploaded image.

    Returns:
        Tuple of (class_confidences, risk_text, gradcam_image).
    """
    if image is None:
        return {}, "Please upload an image.", None

    if MODEL is None:
        # Demo mode: return placeholder results
        return (
            {f"{n} ({fn})": 1.0 / len(CLASS_NAMES) for n, fn in zip(CLASS_NAMES, CLASS_FULL_NAMES)},
            "Model not loaded. Please provide a checkpoint to enable predictions.",
            None,
        )

    # Preprocess
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cleaned = remove_hair(image_bgr)
    normalized = shades_of_gray(cleaned)
    enhanced = apply_clahe(normalized)
    image_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)

    # Transform and predict
    transformed = TRANSFORM(image=image_rgb)
    input_tensor = transformed["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    # Build confidence dict
    confidences = {}
    for i, (name, full_name) in enumerate(zip(CLASS_NAMES, CLASS_FULL_NAMES)):
        confidences[f"{name} ({full_name})"] = float(probs[i])

    # Risk assessment
    pred_idx = torch.argmax(probs).item()
    mel_prob = probs[CLASS_NAMES.index("MEL")].item() if "MEL" in CLASS_NAMES else 0
    bcc_prob = probs[CLASS_NAMES.index("BCC")].item() if "BCC" in CLASS_NAMES else 0
    akiec_prob = probs[CLASS_NAMES.index("AKIEC")].item() if "AKIEC" in CLASS_NAMES else 0
    high_risk = mel_prob + bcc_prob + akiec_prob

    if high_risk > 0.5:
        risk_text = (
            "**HIGH RISK** — The model detects a high probability of a potentially "
            "malignant lesion. Please consult a dermatologist immediately."
        )
    elif high_risk > 0.2:
        risk_text = (
            "**MODERATE RISK** — Some indicators of concern detected. "
            "Consider scheduling a dermatologist appointment."
        )
    else:
        risk_text = (
            "**LOW RISK** — The lesion appears likely benign. "
            "Regular skin checks are still recommended."
        )

    # Grad-CAM
    gradcam_image = None
    try:
        from src.explainability.gradcam import get_gradcam_heatmap, get_target_layer, overlay_heatmap

        target_layer = get_target_layer(MODEL)
        heatmap = get_gradcam_heatmap(MODEL, input_tensor, target_layer, target_class=pred_idx)

        image_size = CONFIG["data"].get("image_size", 224)
        image_resized = cv2.resize(image_rgb, (image_size, image_size))
        image_float = image_resized.astype(np.float32) / 255.0
        gradcam_image = overlay_heatmap(image_float, heatmap)
    except Exception:
        pass

    return confidences, risk_text, gradcam_image


def build_app() -> gr.Blocks:
    """Build the Gradio application."""
    with gr.Blocks(
        title="Skin Cancer Classifier",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown(
            """
            # Skin Cancer Classifier
            ### Hybrid CNN-Transformer Deep Learning Model

            Upload a dermoscopic image of a skin lesion for classification.
            The model classifies lesions into 7 categories from the HAM10000 dataset.

            **Supported Classes:** Melanoma (MEL), Melanocytic Nevi (NV),
            Basal Cell Carcinoma (BCC), Actinic Keratoses (AKIEC),
            Benign Keratosis (BKL), Dermatofibroma (DF), Vascular Lesions (VASC)
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Upload Skin Lesion Image", type="numpy")
                classify_btn = gr.Button("Classify", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_label = gr.Label(label="Classification Results", num_top_classes=7)
                risk_output = gr.Markdown(label="Risk Assessment")

        with gr.Row():
            with gr.Column(scale=1):
                preprocessed = gr.Image(label="After Preprocessing", type="numpy")
            with gr.Column(scale=1):
                gradcam_output = gr.Image(label="Grad-CAM Heatmap", type="numpy")

        classify_btn.click(
            fn=predict,
            inputs=[input_image],
            outputs=[output_label, risk_output, gradcam_output],
        )

        input_image.change(
            fn=preprocess_image_for_display,
            inputs=[input_image],
            outputs=[input_image, preprocessed],
        )

        gr.Markdown(
            """
            ---
            **IMPORTANT DISCLAIMER:** This tool is for **educational and research purposes only**.
            It is **NOT** a certified medical device and should **NEVER** replace professional
            dermatological consultation. Any predictions made by this system should be verified
            by a qualified healthcare professional. Early detection saves lives — when in doubt,
            always consult a dermatologist.

            ---
            *Powered by hybrid CNN-Transformer architecture with attention-based feature fusion.*
            """
        )

    return app


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Launch skin cancer classifier web app")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file")
    parser.add_argument("--port", type=int, default=7860, help="Port to serve on")
    parser.add_argument("--share", action="store_true", help="Create public share link")
    args = parser.parse_args()

    if args.checkpoint:
        load_model_and_config(args.checkpoint, args.config)
    else:
        # Load config only for demo mode
        with open(args.config) as f:
            global CONFIG, CLASS_NAMES, CLASS_FULL_NAMES
            CONFIG = yaml.safe_load(f)
            CLASS_NAMES = CONFIG.get("class_names", [])
            CLASS_FULL_NAMES = CONFIG.get("class_full_names", CLASS_NAMES)

    app = build_app()
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
