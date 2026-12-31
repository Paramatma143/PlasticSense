#!/usr/bin/env python3
"""Evaluate a PlasticSense detector candidate on the audited V4 splits.

The script produces the numbers that the V4 report has to quote:

1. Leak-free test metrics on ``ml/dataset_v4`` (the split that the near-duplicate
   grouping guarantees to be free of train/val leakage).
2. The false-positive rate on the holdout set: images of ambiguous or
   unsupported plastic that were *never* trained on. A candidate that fires on
   those is not safe to deploy, even if its mAP is high.
3. The same metrics on the legacy V2 test split, so the improvement (or the
   regression) against the previous model can be stated honestly.

Nothing is written into the dataset or the model directories: the report goes
to ``--report-dir`` only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from ultralytics import YOLO

DEFAULT_V4_DATA = Path("ml/dataset_v4/data.yaml")
DEFAULT_V2_DATA = Path("ml/dataset_v2/data.yaml")
DEFAULT_HOLDOUT = Path("ml/dataset_v4/holdout")


def collect_holdout_images(holdout_dir: Path) -> List[Path]:
    """Holdout images, read from the manifest written by the V4 builder.

    The builder does not copy the holdout images (they stay in their original
    read-only source folders); the manifest records where each one is.
    """
    manifest = holdout_dir / "holdout_manifest.csv"
    images: List[Path] = []
    if manifest.exists():
        import csv

        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                candidate = Path(row["image"])
                if not candidate.is_absolute():
                    candidate = Path.cwd() / candidate
                if candidate.exists():
                    images.append(candidate)
        return images

    for pattern in ("**/*.jpg", "**/*.jpeg", "**/*.png", "**/*.bmp", "**/*.webp"):
        images.extend(sorted(holdout_dir.glob(pattern)))
    return images


def false_positive_rate(model: YOLO, images: List[Path], conf: float, imgsz: int) -> Dict:
    """Fraction of holdout images on which the model fires at least once."""
    if not images:
        return {"images": 0, "images_with_detections": 0, "false_positive_rate": None}

    detections_per_image: List[int] = []
    classes: Dict[str, int] = {}
    for path in images:
        results = model.predict(
            source=str(path), conf=conf, imgsz=imgsz, device="cpu", verbose=False,
        )
        count = 0
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for conf_value, cls_id in zip(boxes.conf.tolist(), boxes.cls.tolist()):
                count += 1
                name = model.names[int(cls_id)]
                classes[name] = classes.get(name, 0) + 1
        detections_per_image.append(count)

    fired = sum(1 for count in detections_per_image if count > 0)
    return {
        "images": len(images),
        "images_with_detections": fired,
        "false_positive_rate": round(fired / len(images), 4),
        "total_detections": sum(detections_per_image),
        "detections_by_class": classes,
    }


def per_class_metrics(box, names) -> Dict[str, Dict[str, float]]:
    """Per-class precision / recall / mAP50 / mAP50-95.

    ``box.p`` and ``box.r`` are indexed by class id, while ``box.ap50`` and
    ``box.ap`` are indexed by the *row* of the AP table - the mapping between
    the two is ``box.ap_class_index``.
    """
    ap50 = list(box.ap50) if len(box.ap50) else []
    ap = list(box.ap) if len(box.ap) else []
    ap_by_class: Dict[int, tuple] = {}
    for row, class_id in enumerate(box.ap_class_index):
        ap_by_class[int(class_id)] = (
            float(ap50[row]) if row < len(ap50) else 0.0,
            float(ap[row]) if row < len(ap) else 0.0,
        )

    per_class: Dict[str, Dict[str, float]] = {}
    for class_id, name in sorted(names.items()):
        class_id = int(class_id)
        precision = float(box.p[class_id]) if class_id < len(box.p) else 0.0
        recall = float(box.r[class_id]) if class_id < len(box.r) else 0.0
        map50, map50_95 = ap_by_class.get(class_id, (0.0, 0.0))
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
        }
    return per_class


def val_metrics(model: YOLO, data: str, split: str, imgsz: int) -> Dict:
    results = model.val(
        data=data, split=split, imgsz=imgsz, device="cpu", plots=False, verbose=False,
    )
    box = results.box
    return {
        "split": split,
        "data": data,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class": per_class_metrics(box, results.names),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a V4 detector candidate.")
    parser.add_argument("--weights", required=True, help="Path to the candidate .pt")
    parser.add_argument("--v4-data", default=str(DEFAULT_V4_DATA))
    parser.add_argument("--v2-data", default=str(DEFAULT_V2_DATA))
    parser.add_argument("--holdout-dir", default=str(DEFAULT_HOLDOUT))
    parser.add_argument("--report-dir", default="ml/reports/v4")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--skip-v2", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model = YOLO(args.weights)

    report: Dict = {
        "weights": str(Path(args.weights).resolve()),
        "imgsz": args.imgsz,
        "conf_threshold": args.conf,
        "v4_test": val_metrics(model, args.v4_data, "test", args.imgsz),
        "v4_val": val_metrics(model, args.v4_data, "val", args.imgsz),
    }

    holdout_images = collect_holdout_images(Path(args.holdout_dir))
    report["holdout_false_positives"] = false_positive_rate(
        model, holdout_images, args.conf, args.imgsz,
    )

    if not args.skip_v2:
        v2_data = Path(args.v2_data)
        if v2_data.exists():
            report["v2_test_legacy"] = val_metrics(model, str(v2_data), "test", args.imgsz)
        else:
            report["v2_test_legacy"] = None

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"eval_{Path(args.weights).stem}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "v4_test": report["v4_test"],
        "holdout_false_positives": report["holdout_false_positives"],
        "v2_test_legacy": report.get("v2_test_legacy"),
    }, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
