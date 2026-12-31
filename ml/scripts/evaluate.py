#!/usr/bin/env python3
"""
Model Evaluation Script for AI Plastic Polymer YOLO Model.

Evaluates performance on the held-out test (or validation) partition.
Calculates Precision, Recall, mAP@0.50, and mAP@0.50:0.95 overall and per-class.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_pipeline")


def evaluate_model(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "cpu",
    project_dir: Optional[Path] = None,
    name: str = "val_eval",
) -> Dict[str, Any]:
    """
    Runs model evaluation using the Ultralytics val API.
    """
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml}")

    logger.info("Loading model weights from: %s", weights_path)
    model = YOLO(str(weights_path))

    logger.info("Running evaluation on partition: '%s' (Device: %s)", split, device)
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        plots=True,
    )

    # Extract metrics
    box_metrics = metrics.box
    class_map = metrics.names

    results: Dict[str, Any] = {
        "weights": str(weights_path),
        "split": split,
        "overall": {
            "precision": float(box_metrics.mp),
            "recall": float(box_metrics.mr),
            "mAP50": float(box_metrics.map50),
            "mAP50_95": float(box_metrics.map),
        },
        "per_class": {},
    }

    # Per-class breakdown
    if hasattr(box_metrics, "p") and len(box_metrics.p) > 0:
        for idx, (p, r, ap50, ap) in enumerate(
            zip(box_metrics.p, box_metrics.r, box_metrics.ap50, box_metrics.ap)
        ):
            cls_name = class_map.get(idx, f"Class_{idx}")
            results["per_class"][cls_name] = {
                "class_id": idx,
                "precision": float(p),
                "recall": float(r),
                "mAP50": float(ap50),
                "mAP50_95": float(ap),
            }

    return results


def print_evaluation_summary(results: Dict[str, Any]) -> None:
    overall = results["overall"]
    per_class = results.get("per_class", {})

    print("\n" + "=" * 70)
    print("                 MODEL EVALUATION METRICS REPORT")
    print("=" * 70)
    print(f"Weights Evaluated : {results['weights']}")
    print(f"Dataset Split     : {results['split']}")
    print("-" * 70)
    print("OVERALL METRICS:")
    print(f"  Precision (P)   : {overall['precision']:.4f} ({overall['precision']*100:.2f}%)")
    print(f"  Recall (R)      : {overall['recall']:.4f} ({overall['recall']*100:.2f}%)")
    print(f"  mAP@0.50        : {overall['mAP50']:.4f} ({overall['mAP50']*100:.2f}%)")
    print(f"  mAP@0.50:0.95   : {overall['mAP50_95']:.4f} ({overall['mAP50_95']*100:.2f}%)")
    print("-" * 70)

    if per_class:
        print("PER-CLASS METRICS:")
        print(f"{'Class Name':<28} {'P':<10} {'R':<10} {'mAP50':<10} {'mAP50-95':<10}")
        print("-" * 70)
        for name, m in per_class.items():
            print(
                f"{name:<28} "
                f"{m['precision']:<10.3f} "
                f"{m['recall']:<10.3f} "
                f"{m['mAP50']:<10.3f} "
                f"{m['mAP50_95']:<10.3f}"
            )
        print("-" * 70)

    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO waste detection model on test/validation set."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to model weights (.pt). Default: ml/models/best.pt",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data.yaml (default: resolved relative to project root).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "train"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image resolution (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device: 'cpu', 'cuda', '0' (default: 'cpu').",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional path to save JSON metrics report.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    dataset_root = project_root / "ml" / "dataset"
    models_dir = project_root / "ml" / "models"
    runs_dir = project_root / "ml" / "runs"

    weights_path = Path(args.weights) if args.weights else (models_dir / "best.pt")
    data_yaml = Path(args.data) if args.data else (dataset_root / "data.yaml")

    try:
        results = evaluate_model(
            weights_path=weights_path,
            data_yaml=data_yaml,
            split=args.split,
            imgsz=args.imgsz,
            batch_size=args.batch,
            device=args.device,
            project_dir=runs_dir,
            name="evaluate",
        )
        print_evaluation_summary(results)

        if args.json_output:
            json_path = Path(args.json_output)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            logger.info("Saved evaluation JSON report to %s", json_path)

    except Exception as e:
        logger.exception("Evaluation failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
