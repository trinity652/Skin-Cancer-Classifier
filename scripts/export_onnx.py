"""Export trained model to ONNX format for deployment."""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX format")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file")
    parser.add_argument("--output", type=str, default="model.onnx", help="Output ONNX file path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Load model
    from scripts.evaluate import load_model
    model = load_model(args.checkpoint, config)
    model.eval()

    image_size = config["data"].get("image_size", 224)
    dummy_input = torch.randn(1, 3, image_size, image_size)

    logger.info("Exporting model to ONNX: {}", args.output)
    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        opset_version=args.opset,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    # Verify
    import onnx
    onnx_model = onnx.load(args.output)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model exported and verified: {}", args.output)

    # Print model info
    file_size_mb = Path(args.output).stat().st_size / (1024 * 1024)
    logger.info("Model size: {:.1f} MB", file_size_mb)


if __name__ == "__main__":
    main()
