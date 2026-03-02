"""Main training entry point for skin cancer classifier."""

import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import yaml
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.trainer import SkinCancerDataModule, SkinCancerModule
from src.utils.reproducibility import set_seed


def load_config(config_path: str) -> dict:
    """Load and merge configuration files."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Train skin cancer classifier")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument("--data_dir", type=str, default=None, help="Override data directory")
    parser.add_argument("--max_epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--gpus", type=int, default=None, help="Number of GPUs")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.data_dir:
        config["data"]["data_dir"] = args.data_dir
    if args.max_epochs:
        config["training"]["max_epochs"] = args.max_epochs
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.seed:
        config["training"]["seed"] = args.seed

    # Set seed
    seed = config["training"].get("seed", 42)
    set_seed(seed)
    logger.info("Seed set to {}", seed)

    # Create data module
    data_module = SkinCancerDataModule(config)

    # Create model
    model = SkinCancerModule(config)
    logger.info("Model architecture: {}", config["model"]["architecture"])

    # Configure trainer
    callbacks = []
    callbacks.append(pl.callbacks.ModelCheckpoint(
        dirpath="checkpoints",
        filename="skin-cancer-{epoch:02d}-{val_auroc:.4f}",
        monitor="val_auroc",
        mode="max",
        save_top_k=3,
    ))
    callbacks.append(pl.callbacks.EarlyStopping(
        monitor="val_auroc",
        patience=config["training"].get("early_stopping_patience", 7),
        mode="max",
    ))
    callbacks.append(pl.callbacks.LearningRateMonitor(logging_interval="epoch"))

    # Logger
    pl_logger = None
    if args.wandb or config.get("logging", {}).get("use_wandb", False):
        pl_logger = pl.loggers.WandbLogger(
            project=config.get("logging", {}).get("project_name", "skin-cancer-classifier"),
        )

    trainer = pl.Trainer(
        max_epochs=config["training"]["max_epochs"],
        accelerator="auto",
        devices=args.gpus or "auto",
        precision="16-mixed" if config["training"].get("mixed_precision", True) else 32,
        gradient_clip_val=config["training"].get("gradient_clip", 1.0),
        callbacks=callbacks,
        logger=pl_logger,
        log_every_n_steps=config.get("logging", {}).get("log_every_n_steps", 10),
        deterministic=True,
    )

    # Train
    logger.info("Starting training...")
    trainer.fit(model, data_module)

    # Test
    logger.info("Running test evaluation...")
    trainer.test(model, data_module)

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
