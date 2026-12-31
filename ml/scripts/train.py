#!/usr/bin/env python3
"""
Model Training Script for AI Plastic Polymer Classification using YOLO11n.

Supports CPU execution by default and accepts configurable device parameters
(e.g., --device cpu, --device 0, --device cuda).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_pipeline")


def train_model(
    data_yaml: Path,
    model_name: str = "yolo11n.pt",
    epochs: int = 50,
    batch_size: int = 16,
    imgsz: int = 640,
    device: str = "cpu",
    workers: int = 4,
    lr0: float = 0.001,
    patience: int = 20,
    project_dir: Optional[Path] = None,
    experiment_name: str = "yolo11_polymer_recycling",
    seed: int = 42,
) -> Path:
    """
    Executes transfer learning and fine-tuning with YOLO11n.
    """
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml}")

    logger.info("Initializing YOLO model: %s", model_name)
    model = YOLO(model_name)

    logger.info("Training configuration:")
    logger.info("  Dataset Config : %s", data_yaml)
    logger.info("  Target Device  : %s", device)
    logger.info("  Epochs         : %d", epochs)
    logger.info("  Batch Size     : %d", batch_size)
    logger.info("  Image Size     : %d", imgsz)
    logger.info("  Workers        : %d", workers)
    logger.info("  Seed           : %d", seed)

    # Train model
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        workers=workers,
        lr0=lr0,
        patience=patience,
        project=str(project_dir),
        name=experiment_name,
        seed=seed,
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    # Resolve output weights
    train_save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (project_dir / experiment_name)
    best_weights = train_save_dir / "weights" / "best.pt"
    last_weights = train_save_dir / "weights" / "last.pt"

    # Copy best weights to canonical models directory
    if best_weights.exists():
        canonical_models_dir = project_dir.parent / "models"
        canonical_models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, canonical_models_dir / "best.pt")
        if last_weights.exists():
            shutil.copy2(last_weights, canonical_models_dir / "last.pt")
        logger.info("Copied best weights to canonical location: %s", canonical_models_dir / "best.pt")

    return best_weights


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train YOLO11n waste detection model on CPU/GPU."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data.yaml (default: resolved relative to project root).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Pretrained model weights to start from (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Training batch size (default: 16).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image resolution (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Compute device: 'cpu', 'cuda', '0', etc. (default: 'cpu').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="DataLoader worker count (default: 2 for CPU).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience epochs (default: 20).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolo11_recycling",
        help="Experiment run name.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )

    args = parser.parse_args()

    # Dynamic path resolution
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    dataset_root = project_root / "ml" / "dataset"
    runs_dir = project_root / "ml" / "runs"

    data_yaml = Path(args.data) if args.data else (dataset_root / "data.yaml")

    try:
        best_pt = train_model(
            data_yaml=data_yaml,
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            patience=args.patience,
            project_dir=runs_dir,
            experiment_name=args.name,
            seed=args.seed,
        )
        print("\n" + "=" * 70)
        print("                 TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print(f"Best Weights Saved At : {best_pt}")
        print("=" * 70 + "\n")
    except Exception as e:
        logger.exception("Training failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
