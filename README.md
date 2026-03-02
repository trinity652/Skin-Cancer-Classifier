# Skin Cancer Classifier

Modern deep learning-based skin cancer classification using hybrid CNN-Transformer architectures with attention-based feature fusion.

## Overview

This project implements a state-of-the-art skin cancer classification system that combines Convolutional Neural Networks (EfficientNetV2, ConvNeXtV2) with Vision Transformers (ViT, Swin Transformer) through an adaptive attention-based fusion mechanism. The system classifies dermoscopic images into 7 skin lesion categories from the HAM10000 dataset.

### Architecture

```mermaid
flowchart TB
    subgraph Input
        A[Dermoscopic Image]
    end

    subgraph Preprocessing
        B[Hair Removal<br/>DullRazor]
        C[Color Normalization<br/>Shades of Gray]
        D[Contrast Enhancement<br/>CLAHE]
    end

    subgraph DualStream["Dual-Stream Feature Extraction"]
        E[CNN Backbone<br/>EfficientNetV2 / ConvNeXtV2]
        F[Transformer Backbone<br/>ViT / Swin Transformer V2]
    end

    subgraph Fusion["Attention-Based Fusion"]
        G[Channel Attention]
        H[Cross-Attention]
        I[Gating Mechanism]
    end

    subgraph Output
        J[Classification Head<br/>7 Classes]
        K[Grad-CAM Heatmap]
        L[Risk Assessment]
    end

    A --> B --> C --> D
    D --> E & F
    E & F --> G --> H --> I
    I --> J & K & L
```

### Supported Classes (HAM10000)

| Abbreviation | Full Name | Samples |
|---|---|---|
| **MEL** | Melanoma | 1,113 |
| **NV** | Melanocytic Nevi | 6,705 |
| **BCC** | Basal Cell Carcinoma | 514 |
| **AKIEC** | Actinic Keratoses | 327 |
| **BKL** | Benign Keratosis-like Lesion | 1,099 |
| **DF** | Dermatofibroma | 115 |
| **VASC** | Vascular Lesions | 142 |

## Key Features

- **Hybrid CNN-Transformer Architecture** — Dual-stream feature extraction combining the local feature learning of CNNs with the global attention of Transformers
- **Attention-Based Feature Fusion** — Channel attention, cross-attention, and learned gating for optimal feature combination
- **Advanced Preprocessing** — DullRazor hair removal, color constancy, CLAHE contrast enhancement
- **U-Net Lesion Segmentation** — Optional lesion isolation for improved classification
- **Class Imbalance Handling** — Focal loss, label smoothing, weighted sampling, Mixup/CutMix
- **Comprehensive Evaluation** — Accuracy, AUROC, F1, sensitivity, specificity, confusion matrices, ROC curves
- **Explainability (XAI)** — Grad-CAM, LIME, and SHAP for model interpretability
- **Web Interface** — Gradio-based app with real-time predictions and Grad-CAM overlays
- **ONNX Export** — Model export for edge deployment

## Project Structure

```
Skin-Cancer-Classifier/
├── configs/                    # YAML configuration files
│   ├── default.yaml            # Default training config
│   ├── model/                  # Model-specific configs
│   └── data/                   # Dataset configs
├── src/
│   ├── data/                   # Data loading, augmentation, sampling
│   ├── preprocessing/          # Hair removal, normalization, segmentation
│   ├── models/                 # Model architectures
│   │   ├── efficientnet.py     # EfficientNetV2 backbone
│   │   ├── convnext.py         # ConvNeXtV2 backbone
│   │   ├── vit.py              # Vision Transformer backbone
│   │   ├── swin.py             # Swin Transformer V2 backbone
│   │   ├── fusion.py           # Attention-based feature fusion
│   │   ├── hybrid_model.py     # Full hybrid classifier
│   │   └── legacy/             # Original SIFT/SURF+BoVW code
│   ├── training/               # Trainer, losses, schedulers
│   ├── evaluation/             # Metrics, confusion matrix, ROC curves
│   ├── explainability/         # Grad-CAM, LIME, SHAP
│   └── utils/                  # Visualization, reproducibility
├── scripts/                    # CLI entry points
│   ├── train.py                # Training script
│   ├── evaluate.py             # Evaluation script
│   ├── predict.py              # Single image prediction
│   └── export_onnx.py          # ONNX export
├── web_app/                    # Gradio web interface
├── tests/                      # Unit tests
├── legacy/                     # Original codebase (preserved)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended for training)

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/trinity652/Skin-Cancer-Classifier.git
cd Skin-Cancer-Classifier

# Install with pip
pip install -r requirements.txt

# Or install as a package
pip install -e .

# For development dependencies
pip install -e ".[dev]"
```

## Dataset Setup

### HAM10000 (Primary Dataset)

1. **Via Kaggle API:**
```bash
pip install kaggle
# Configure Kaggle credentials: https://github.com/Kaggle/kaggle-api#api-credentials
python -c "from src.data.download import download_ham10000; download_ham10000()"
```

2. **Manual Download:**
   - Download from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
   - Extract to `./data/ham10000/`

3. **Create Splits:**
```python
from src.data.download import create_stratified_splits

create_stratified_splits(
    metadata_csv="data/ham10000/HAM10000_metadata.csv",
    image_dirs=["data/ham10000/HAM10000_images_part_1", "data/ham10000/HAM10000_images_part_2"],
    output_dir="data",
)
```

## Quick Start

### Training

```bash
# Train with default config (EfficientNetV2-S + Swin-V2-S hybrid)
python scripts/train.py --config configs/default.yaml --data_dir ./data

# Train with specific backbone
python scripts/train.py --config configs/model/efficientnet.yaml

# Override hyperparameters
python scripts/train.py --config configs/default.yaml --lr 0.0005 --batch_size 64 --max_epochs 50

# Enable Weights & Biases logging
python scripts/train.py --config configs/default.yaml --wandb
```

### Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/model_best.pth \
    --data_dir data/test \
    --output_dir results
```

### Single Image Prediction

```bash
python scripts/predict.py \
    --image path/to/lesion.jpg \
    --checkpoint checkpoints/model_best.pth \
    --preprocess \
    --gradcam
```

### Web Application

```bash
python web_app/app.py --checkpoint checkpoints/model_best.pth --share
```

### Export to ONNX

```bash
python scripts/export_onnx.py --checkpoint checkpoints/model_best.pth --output model.onnx
```

## Model Configurations

| Configuration | CNN Backbone | Transformer Backbone | Params (approx) |
|---|---|---|---|
| `hybrid_fusion` (default) | EfficientNetV2-S | Swin-V2-S | ~70M |
| `efficientnet_vit` | EfficientNetV2-S | ViT-B/16 | ~110M |
| `convnext_swin` | ConvNeXtV2-Base | Swin-V2-S | ~115M |

## Training Pipeline

The training uses a 3-phase transfer learning strategy:

1. **Phase 1 (5 epochs):** Freeze both backbones, train only the fusion module and classification head
2. **Phase 2 (15 epochs):** Unfreeze the last 3 blocks of each backbone for gradual adaptation
3. **Phase 3 (10 epochs):** Full fine-tuning with reduced learning rate

### Loss Function

Combined loss: `0.7 * FocalLoss(gamma=2.0) + 0.3 * LabelSmoothingCE(smoothing=0.1)`

- **Focal Loss** handles class imbalance by down-weighting easy examples
- **Label Smoothing** prevents overconfident predictions

## Research References

| Paper / System | Year | Accuracy | Dataset |
|---|---|---|---|
| MedFusionNet (ConvNeXt + ViT + attention) | 2025 | 98.80% | HAM10000 |
| SkinEHDLF (ConvNeXt + EfficientNet + Swin) | 2025 | 98.76% | ISIC 2024 |
| EViT-Dens169 (ViT + DenseNet169) | 2025 | 97.1% | ISIC 2018 |
| ConvNeXtV2 + Focal Self-Attention | 2025 | 93.60% | HAM10000 |
| SkinTrans (Modified ViT) | 2024 | 94.3% | HAM10000 |

## Legacy Pipeline

The original SIFT/SURF + Bag of Visual Words pipeline is preserved in the `legacy/` directory and wrapped as `src/models/legacy/sift_bovw.py` for comparison:

| Metric | Legacy (SIFT+BoVW) | Modern (Hybrid DL) |
|---|---|---|
| Accuracy | ~60-70% | **93-98%** |
| Explainability | None | Grad-CAM + LIME + SHAP |
| Classes | 3 | 7 |

## Medical Disclaimer

**This system is designed for research and educational purposes only.** It is **not** a certified medical device and should never replace professional dermatological consultation. Any predictions made by this system should be verified by a qualified healthcare professional. Early detection saves lives — when in doubt, always consult a dermatologist.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request
