#!/usr/bin/env python3
"""Capture real camera frames for PlasticSense dataset work.

The tool is deliberately conservative about labels:

* A captured frame is written to disk as a JPEG plus a row in a CSV manifest.
* A YOLO label file is written **only** when a human explicitly declares the
  material of the frame (``--declare-class``) and, for positive classes, also
  declares the object box (``--declare-box``). Nothing is inferred from the
  image content, so no fabricated label can enter the dataset.
* For ``--declare-class background`` the frame must additionally pass the
  "empty platform" test (a large, bright, low-texture region is present), which
  is what an empty weighing platform looks like from the machine camera.

The manifest also records the result of running the currently configured
detector over each frame (``--detect``), which produces an honest, measured
false-positive rate for real camera frames instead of an assumed one.

Examples
--------
Capture 200 raw frames from the machine camera (no labels written)::

    python ml/scripts/collect_camera_data.py --source /dev/video2 --count 200 \
        --out ml/raw_datasets/camera/run1 --detect

Capture empty-platform negatives once the operator confirms the platform is
empty (only frames that pass the empty-platform test are labelled)::

    python ml/scripts/collect_camera_data.py --source /dev/video2 --count 100 \
        --out ml/raw_datasets/camera/empty --declare-class background \
        --require-empty-platform
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("collect_camera_data")

CANONICAL_CLASSES = {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}
CLASS_ID_BY_NAME = {name: idx for idx, name in CANONICAL_CLASSES.items()}

# Empty-platform detection thresholds (tunable via CLI).
PLATFORM_MIN_V = 185        # HSV value floor for "white"
PLATFORM_MAX_S = 55         # HSV saturation ceiling for "white"
PLATFORM_MIN_COVERAGE = 0.10  # fraction of the frame the platform must cover
PLATFORM_MAX_COVERAGE = 0.85  # a platform filling the frame is not a platform


def platform_metrics(frame: np.ndarray) -> Dict[str, float]:
    """Describe the largest bright, low-saturation region in the frame.

    Returns coverage (fraction of frame), mean value/saturation inside the
    region and its texture (mean absolute Laplacian). A flat white weighing
    platform shows high coverage, high value, low saturation and low texture.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2].astype(np.float32)
    saturation = hsv[:, :, 1].astype(np.float32)
    mask = ((value > PLATFORM_MIN_V) & (saturation < PLATFORM_MAX_S)).astype(np.uint8)
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best_area = 0
    best_label = 0
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_label = index
    frame_area = float(frame.shape[0] * frame.shape[1])
    coverage = best_area / frame_area if frame_area else 0.0
    if best_area == 0:
        return {
            "platform_coverage": 0.0,
            "platform_value": 0.0,
            "platform_saturation": 0.0,
            "platform_texture": 0.0,
        }
    region_mask = labels == best_label
    region_values = value[region_mask]
    region_saturation = saturation[region_mask]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    texture = float(laplacian[region_mask].mean())
    return {
        "platform_coverage": round(coverage, 4),
        "platform_value": round(float(region_values.mean()), 2),
        "platform_saturation": round(float(region_saturation.mean()), 2),
        "platform_texture": round(texture, 3),
    }


def looks_like_empty_platform(metrics: Dict[str, float]) -> bool:
    """True when the frame plausibly shows an empty white platform."""
    coverage = metrics["platform_coverage"]
    texture = metrics["platform_texture"]
    return (
        PLATFORM_MIN_COVERAGE <= coverage <= PLATFORM_MAX_COVERAGE
        and texture < 12.0
        and metrics["platform_value"] >= 185
    )


def open_camera(source: str, width: int, height: int) -> Optional[cv2.VideoCapture]:
    capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    actual = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    logger.info("Camera %s opened at %sx%s (requested %sx%s)", source, actual[0], actual[1], width, height)
    return capture


def parse_box(text: str) -> Optional[Tuple[float, float, float, float]]:
    """Parse "x1,y1,x2,y2" pixel coordinates into a normalized YOLO box."""
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
    except ValueError:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture real camera frames for PlasticSense.")
    parser.add_argument("--source", default="/dev/video0", help="Camera node or index.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (must not exist).")
    parser.add_argument("--count", type=int, default=100, help="Number of frames to capture.")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between frames.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--declare-class",
        choices=sorted(list(CLASS_ID_BY_NAME) + ["background"]),
        default=None,
        help="Operator-declared material of every captured frame.",
    )
    parser.add_argument(
        "--declare-box",
        default=None,
        help='Pixel box "x1,y1,x2,y2" of the declared object (required for a positive class).',
    )
    parser.add_argument(
        "--require-empty-platform",
        action="store_true",
        help="Only label frames that pass the empty-platform test (background class only).",
    )
    parser.add_argument("--detect", action="store_true", help="Run the configured detector over each frame.")
    parser.add_argument("--weights", type=Path, default=None, help="Override the detector checkpoint.")
    args = parser.parse_args()

    if args.out.exists():
        logger.error("Refusing to overwrite existing output directory: %s", args.out)
        return 2
    images_dir = args.out / "images"
    labels_dir = args.out / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)

    detector = None
    if args.detect:
        try:
            from plasticsense.config import WEIGHTS_PATH
            from ml.detector import PolymerDetector

            weights = args.weights or WEIGHTS_PATH
            logger.info("Loading detector %s", weights)
            detector = PolymerDetector(weights_path=str(weights), conf_threshold=0.25)
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.error("Could not initialise the detector: %s", exc)
            return 3

    box = parse_box(args.declare_box) if args.declare_box else None
    if args.declare_class and args.declare_class != "background" and box is None:
        logger.error("--declare-class %s requires --declare-box", args.declare_class)
        return 2

    capture = open_camera(args.source, args.width, args.height)
    if capture is None:
        logger.error("Could not open camera source %s", args.source)
        return 4

    rows: List[Dict] = []
    written = 0
    skipped = 0
    try:
        for index in range(args.count):
            ok, frame = capture.read()
            if not ok or frame is None:
                logger.warning("Frame %d could not be read; skipping.", index)
                skipped += 1
                continue
            metrics = platform_metrics(frame)
            name = f"cam_{index:05d}.jpg"
            path = images_dir / name
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            row: Dict = {
                "image": name,
                "frame_index": index,
                "timestamp": round(time.time(), 3),
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "mean_bgr": ",".join(f"{v:.1f}" for v in frame.reshape(-1, 3).mean(axis=0)),
                **metrics,
                "empty_platform": int(looks_like_empty_platform(metrics)),
                "declared_class": args.declare_class or "",
                "label_written": 0,
                "detections": "",
            }
            if detector is not None:
                decision = detector.predict_frame(frame=frame, frame_id=index)
                row["detections"] = json.dumps(
                    [
                        {
                            "class": d.class_name,
                            "conf": round(d.confidence, 4),
                            "bbox": [round(v, 1) for v in d.bbox.to_int_xyxy()],
                        }
                        for d in decision.detections
                    ]
                )
                row["status"] = decision.status

            # Labels are only written from an explicit operator declaration.
            if args.declare_class == "background":
                if args.require_empty_platform and not row["empty_platform"]:
                    logger.info("Frame %d skipped: does not look like an empty platform.", index)
                    skipped += 1
                    row["label_written"] = 0
                    rows.append(row)
                    continue
                (labels_dir).mkdir(parents=True, exist_ok=True)
                (labels_dir / f"{path.stem}.txt").write_text("", encoding="utf-8")
                row["label_written"] = 1
            elif args.declare_class is not None and box is not None:
                height, width = frame.shape[:2]
                x1, y1, x2, y2 = box
                xc = ((x1 + x2) / 2) / width
                yc = ((y1 + y2) / 2) / height
                bw = (x2 - x1) / width
                bh = (y2 - y1) / height
                cls_id = CLASS_ID_BY_NAME[args.declare_class]
                (labels_dir).mkdir(parents=True, exist_ok=True)
                (labels_dir / f"{path.stem}.txt").write_text(
                    f"{cls_id} {xc:.8g} {yc:.8g} {bw:.8g} {bh:.8g}\n", encoding="utf-8"
                )
                row["label_written"] = 1
            rows.append(row)
            written += 1
            time.sleep(max(0.0, args.interval))
    finally:
        capture.release()

    manifest = args.out / "frames_manifest.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "source": args.source,
        "frames_written": written,
        "frames_skipped": skipped,
        "declared_class": args.declare_class,
        "require_empty_platform": args.require_empty_platform,
        "empty_platform_frames": sum(r["empty_platform"] for r in rows),
        "labels_written": sum(r["label_written"] for r in rows),
        "detector_used": bool(detector),
    }
    if detector is not None:
        detection_counts: Dict[str, int] = {}
        frames_with_detections = 0
        for row in rows:
            raw = row.get("detections") or "[]"
            found = json.loads(raw)
            if found:
                frames_with_detections += 1
            for det in found:
                detection_counts[det["class"]] = detection_counts.get(det["class"], 0) + 1
        summary["frames_with_detections"] = frames_with_detections
        summary["detections_by_class"] = detection_counts
        summary["detection_rate_per_frame"] = (
            round(frames_with_detections / len(rows), 4) if rows else 0.0
        )
    (args.out / "capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
