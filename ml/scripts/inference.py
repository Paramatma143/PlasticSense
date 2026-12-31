#!/usr/bin/env python3
"""
Standalone Inference Script for AI Plastic Polymer YOLO Model.

Runs inference on single images, directories of images, or test samples,
rendering bounding boxes and producing structured JSON detections.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from PIL import Image
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("inference_pipeline")


def run_inference(
    weights_path: Path,
    source: Path,
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.45,
    device: str = "cpu",
    imgsz: int = 640,
    save_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Executes YOLO inference and returns structured detection objects.
    """
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")
    if not source.exists():
        raise FileNotFoundError(f"Inference source not found at: {source}")

    logger.info("Loading model weights: %s", weights_path)
    model = YOLO(str(weights_path))

    logger.info(
        "Running inference on: %s (Conf: %.2f, IoU: %.2f, Device: %s)",
        source,
        conf_threshold,
        iou_threshold,
        device,
    )

    results = model.predict(
        source=str(source),
        conf=conf_threshold,
        iou=iou_threshold,
        device=device,
        imgsz=imgsz,
        save=bool(save_dir),
        project=str(save_dir.parent) if save_dir else None,
        name=save_dir.name if save_dir else None,
        exist_ok=True,
        verbose=False,
    )

    all_detections: List[Dict[str, Any]] = []

    for r in results:
        orig_img_path = Path(r.path)
        img_h, img_w = r.orig_shape

        boxes = r.boxes
        detected_objects: List[Dict[str, Any]] = []

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                cls_name = model.names.get(cls_id, f"class_{cls_id}")
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                xywhn = box.xywhn[0].tolist()  # normalized [x_c, y_c, w, h]

                detected_objects.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox_pixels": {
                        "x1": round(xyxy[0], 1),
                        "y1": round(xyxy[1], 1),
                        "x2": round(xyxy[2], 1),
                        "y2": round(xyxy[3], 1),
                    },
                    "bbox_normalized": {
                        "x_center": round(xywhn[0], 4),
                        "y_center": round(xywhn[1], 4),
                        "width": round(xywhn[2], 4),
                        "height": round(xywhn[3], 4),
                    },
                })

        all_detections.append({
            "image_name": orig_img_path.name,
            "image_path": str(orig_img_path),
            "image_dimensions": {"width": img_w, "height": img_h},
            "num_detections": len(detected_objects),
            "detections": detected_objects,
        })

    return all_detections


def print_detections_summary(detections_list: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 70)
    print("                    INFERENCE RESULTS SUMMARY")
    print("=" * 70)

    for item in detections_list:
        print(f"File: {item['image_name']} ({item['image_dimensions']['width']}x{item['image_dimensions']['height']})")
        print(f"Total Objects Detected: {item['num_detections']}")
        print("-" * 70)

        if item["detections"]:
            print(f"{'Class ID':<10} {'Class Name':<25} {'Confidence':<12} {'Bounding Box (x1, y1, x2, y2)'}")
            print("-" * 70)
            for d in item["detections"]:
                b = d["bbox_pixels"]
                box_str = f"[{b['x1']}, {b['y1']}, {b['x2']}, {b['y2']}]"
                print(f"{d['class_id']:<10} {d['class_name']:<25} {d['confidence']:<12.2%} {box_str}")
        else:
            print("  (No objects detected matching confidence threshold)")
        print("-" * 70)

    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standalone inference with YOLO waste detection model."
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to an image file or directory of images.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to model weights (.pt). Default: ml/models/best.pt (or fallback yolo11n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Confidence threshold (default: 0.40).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU NMS threshold (default: 0.45).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device: 'cpu', 'cuda', '0' (default: 'cpu').",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (default: 640).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save visual detection overlay images (default: ml/runs/inference).",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional path to export raw JSON detection results.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    models_dir = project_root / "ml" / "models"
    runs_dir = project_root / "ml" / "runs"

    # Default weights lookup: best.pt, or fallback to yolo11n.pt
    if args.weights:
        weights_path = Path(args.weights)
    elif (models_dir / "best.pt").exists():
        weights_path = models_dir / "best.pt"
    else:
        weights_path = Path("yolo11n.pt")

    source_path = Path(args.source)
    save_dir = Path(args.save_dir) if args.save_dir else (runs_dir / "inference")

    try:
        detections = run_inference(
            weights_path=weights_path,
            source=source_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            device=args.device,
            imgsz=args.imgsz,
            save_dir=save_dir,
        )

        print_detections_summary(detections)

        if args.json_output:
            out_file = Path(args.json_output)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(detections, f, indent=2)
            logger.info("Saved JSON detections to: %s", out_file)

        if save_dir:
            logger.info("Visual detection overlays saved in: %s", save_dir)

    except Exception as e:
        logger.exception("Inference failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
