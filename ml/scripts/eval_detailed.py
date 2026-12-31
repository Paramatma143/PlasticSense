#!/usr/bin/env python3
"""Detailed offline evaluation & error analysis for PlasticSense.

Consumes the raw low-confidence predictions exported by ``export_predictions.py``
and computes, without re-running the model:

* Detection precision / recall / F1 at a given confidence & IoU (class-agnostic
  localisation, then class comparison).
* Object-level polymer classification accuracy on matched ground-truth objects
  (the metric the V3 objective is defined against), with per-class breakdown.
* A GT-vs-prediction confusion matrix including a background (false-positive)
  column.
* False-positive counts on empty/background images (images with no GT boxes).
* A confidence-threshold sweep (for validation-only tuning).
* Optional rendered error sheets (GT in green, prediction in red).

All metrics are measured. Nothing is assumed or fabricated.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_detailed")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_gt(data_yaml: Path, split: str) -> Dict[str, List[Tuple[int, float, float, float, float]]]:
    """Load ground-truth boxes (class_id, x1, y1, x2, y2) in normalised coords."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"]) if Path(cfg["path"]).is_absolute() else (data_yaml.parent / cfg["path"]).resolve()
    rel = cfg.get(split)
    if not rel:
        raise ValueError(f"data.yaml has no '{split}' key")
    images_dir = root / rel
    # data.yaml split points at .../images; labels are a sibling directory.
    labels_dir = images_dir.parent / "labels"
    gt: Dict[str, List[Tuple[int, float, float, float, float]]] = {}
    for image in sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        label = labels_dir / f"{image.stem}.txt"
        boxes: List[Tuple[int, float, float, float, float]] = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls = int(parts[0])
                xc, yc, w, h = (float(v) for v in parts[1:])
                boxes.append((cls, xc, yc, w, h))
        gt[str(image)] = boxes
    return gt


def load_predictions(npz_path: Path) -> List[Dict[str, Any]]:
    data = np.load(npz_path, allow_pickle=True)
    return list(data["records"])


def gt_to_xyxy(box, width: float, height: float) -> Tuple[float, float, float, float]:
    cls, xc, yc, w, h = box
    x1 = (xc - w / 2.0) * width
    y1 = (yc - h / 2.0) * height
    x2 = (xc + w / 2.0) * width
    y2 = (yc + h / 2.0) * height
    return (cls, x1, y1, x2, y2)


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Core matching
# --------------------------------------------------------------------------- #
def evaluate_split(
    predictions: List[Dict[str, Any]],
    gt: Dict[str, List[Tuple[int, float, float, float, float]]],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Match predictions to GT and derive metrics at one operating point."""
    n_gt = [0] * len(CLASS_NAMES)
    n_matched = [0] * len(CLASS_NAMES)
    n_correct = [0] * len(CLASS_NAMES)  # matched AND correctly classified
    n_pred = [0] * len(CLASS_NAMES)
    n_tp = [0] * len(CLASS_NAMES)
    confusion = defaultdict(int)  # (gt_cls, pred_cls) -> count; pred_cls=-1 == background (missed)

    empty_images = [img for img, boxes in gt.items() if len(boxes) == 0]
    fp_on_empty = 0
    preds_on_empty = 0

    pred_by_image = {str(r["image"]): r for r in predictions}

    for image, boxes in gt.items():
        record = pred_by_image.get(str(image))
        width = float(record["width"]) if record else 0.0
        height = float(record["height"]) if record else 0.0
        if not record:
            width = height = 1000.0  # no predictions; GT still counted as missed

        # Ground truth converted to xyxy pixels.
        gt_xyxy = [gt_to_xyxy(b, width, height) for b in boxes]
        for b in gt_xyxy:
            n_gt[b[0]] += 1

        # Predictions above the operating confidence threshold.
        preds: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        if record:
            for (x1, y1, x2, y2), conf, cls in zip(
                record["boxes_xyxy"], record["confidences"], record["class_ids"]
            ):
                if conf >= conf_threshold:
                    n_pred[int(cls)] += 1
                    preds.append((int(cls), float(conf), (float(x1), float(y1), float(x2), float(y2))))

        if not gt_xyxy:
            preds_on_empty += len(preds)
            fp_on_empty += len(preds)

        # Greedy one-to-one matching by descending confidence (class-agnostic
        # localisation). Each GT can be matched at most once.
        preds.sort(key=lambda p: p[1], reverse=True)
        used_gt = [False] * len(gt_xyxy)
        matches: List[Tuple[int, int]] = []  # (gt_index, pred_index)
        for pi, (_pcls, _pconf, pbox) in enumerate(preds):
            best_gi, best_iou = -1, iou_threshold
            for gi, (_gcls, gx1, gy1, gx2, gy2) in enumerate(gt_xyxy):
                if used_gt[gi]:
                    continue
                score = iou(pbox, (gx1, gy1, gx2, gy2))
                if score >= best_iou:
                    best_iou, best_gi = score, gi
            if best_gi >= 0:
                used_gt[best_gi] = True
                matches.append((best_gi, pi))

        matched_gt = {gi for gi, _ in matches}
        # Confusion / classification accounting.
        for gi, pred_idx in matches:
            gcls = gt_xyxy[gi][0]
            pcls = preds[pred_idx][0]
            confusion[(gcls, pcls)] += 1
            n_matched[gcls] += 1
            if gcls == pcls:
                n_tp[pcls] += 1
                n_correct[gcls] += 1
        for gi, (gcls, *_rest) in enumerate(gt_xyxy):
            if gi not in matched_gt:
                confusion[(gcls, -1)] += 1  # missed -> background

    total_gt = sum(n_gt)
    total_pred = sum(n_pred)
    total_tp = sum(n_tp)

    per_class = {}
    for cid, name in CLASS_NAMES.items():
        precision = n_tp[cid] / n_pred[cid] if n_pred[cid] else 0.0
        recall = n_tp[cid] / n_gt[cid] if n_gt[cid] else 0.0
        acc = n_correct[cid] / n_matched[cid] if n_matched[cid] else 0.0
        per_class[name] = {
            "class_id": cid,
            "gt": n_gt[cid],
            "predictions": n_pred[cid],
            "tp": n_tp[cid],
            "matched": n_matched[cid],
            "correct": n_correct[cid],
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "classification_accuracy_matched": round(acc, 4),
        }

    precision = total_tp / total_pred if total_pred else 0.0
    recall = total_tp / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    matched_total = sum(n_matched)
    correct_total = sum(n_correct)
    accuracy_matched = correct_total / matched_total if matched_total else 0.0
    accuracy_end_to_end = correct_total / total_gt if total_gt else 0.0

    return {
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "totals": {
            "gt_objects": total_gt,
            "predictions": total_pred,
            "tp": total_tp,
            "fp": total_pred - total_tp,
            "fn": total_gt - total_tp,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "object_level_classification": {
            "note": (
                "Predictions are matched to GT one-to-one by highest IoU (class-agnostic) "
                "at the stated IoU threshold. 'accuracy_matched' counts only matched GT "
                "objects; 'accuracy_end_to_end' counts missed GT as errors."
            ),
            "matched_objects": matched_total,
            "correctly_classified": correct_total,
            "accuracy_matched": round(accuracy_matched, 4),
            "accuracy_end_to_end": round(accuracy_end_to_end, 4),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "classes": [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))] + ["MISSED"],
            "matrix": [
                [
                    confusion.get((g, p), 0) for p in list(CLASS_NAMES.keys()) + [-1]
                ]
                for g in CLASS_NAMES.keys()
            ],
        },
        "empty_scenes": {
            "empty_images": len(empty_images),
            "predictions_on_empty_images": preds_on_empty,
            "false_positives_on_empty_images": fp_on_empty,
            "mean_fp_per_empty_image": round(fp_on_empty / len(empty_images), 4) if empty_images else 0.0,
        },
    }


def threshold_sweep(
    predictions: List[Dict[str, Any]],
    gt: Dict[str, List[Tuple[int, float, float, float, float]]],
    iou_threshold: float = 0.5,
    thresholds: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """Sweep confidence thresholds and return detection F1 at each operating point."""
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
    rows = []
    for thr in thresholds:
        res = evaluate_split(predictions, gt, conf_threshold=thr, iou_threshold=iou_threshold)
        totals = res["totals"]
        cls = res["object_level_classification"]
        rows.append({
            "conf": thr,
            "precision": totals["precision"],
            "recall": totals["recall"],
            "f1": totals["f1"],
            "accuracy_matched": cls["accuracy_matched"],
            "accuracy_end_to_end": cls["accuracy_end_to_end"],
            "fp_empty": res["empty_scenes"]["false_positives_on_empty_images"],
        })
    return rows


# --------------------------------------------------------------------------- #
# Rendering (optional; requires OpenCV)
# --------------------------------------------------------------------------- #
def render_error_sheet(
    predictions: List[Dict[str, Any]],
    gt: Dict[str, List[Tuple[int, float, float, float, float]]],
    out_dir: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    max_images: int = 40,
) -> int:
    try:
        import cv2
    except Exception:
        logger.warning("OpenCV unavailable; skipping error sheet rendering.")
        return 0

    pred_by_image = {str(r["image"]): r for r in predictions}
    # Collect images with at least one error (wrong class, missed, or FP).
    error_images: List[str] = []
    for image, boxes in gt.items():
        record = pred_by_image.get(image)
        width = float(record["width"]) if record else 1000.0
        height = float(record["height"]) if record else 1000.0
        gt_xyxy = [gt_to_xyxy(b, width, height) for b in boxes]
        preds = []
        if record:
            for (x1, y1, x2, y2), conf, cls in zip(record["boxes_xyxy"], record["confidences"], record["class_ids"]):
                if conf >= conf_threshold:
                    preds.append((int(cls), float(conf), (float(x1), float(y1), float(x2), float(y2))))
        # Match
        preds.sort(key=lambda p: p[1], reverse=True)
        used_gt = [False] * len(gt_xyxy)
        matched_preds = set()
        has_error = False
        for pi, (pcls, _pconf, pbox) in enumerate(preds):
            best_gi, best_iou = -1, iou_threshold
            for gi, (gcls, gx1, gy1, gx2, gy2) in enumerate(gt_xyxy):
                if used_gt[gi]:
                    continue
                score = iou(pbox, (gx1, gy1, gx2, gy2))
                if score >= best_iou:
                    best_iou, best_gi = score, gi
            if best_gi >= 0:
                used_gt[best_gi] = True
                matched_preds.add(pi)
                if gt_xyxy[best_gi][0] != pcls:
                    has_error = True
            else:
                has_error = True  # false positive
        if any(not u for u in used_gt):
            has_error = True  # false negative
        if has_error:
            error_images.append(image)

    if not error_images:
        logger.info("No error images to render.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for image in error_images[:max_images]:
        record = pred_by_image.get(image)
        img = cv2.imread(str(image))
        if img is None:
            continue
        h, w = img.shape[:2]
        for box in gt.get(image, []):
            _cls, gx1, gy1, gx2, gy2 = gt_to_xyxy(box, w, h)
            cv2.rectangle(img, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (0, 220, 0), 2)
            cv2.putText(img, f"GT {CLASS_NAMES.get(box[0], box[0])}", (int(gx1), max(14, int(gy1) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
        if record:
            for (x1, y1, x2, y2), conf, cls in zip(record["boxes_xyxy"], record["confidences"], record["class_ids"]):
                if conf < conf_threshold:
                    continue
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 235), 2)
                cv2.putText(img, f"{CLASS_NAMES.get(int(cls), cls)} {conf:.2f}", (int(x1), int(y2) + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 235), 1, cv2.LINE_AA)
        out_path = out_dir / (Path(image).stem[:60] + "_err.jpg")
        cv2.imwrite(str(out_path), img)
        written += 1
    logger.info("Rendered %d error images to %s", written, out_dir)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detailed offline evaluation for PlasticSense.")
    parser.add_argument("--npz", type=Path, required=True, help="Exported predictions .npz")
    parser.add_argument("--data", type=Path, required=True, help="data.yaml")
    parser.add_argument("--split", type=str, required=True, choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=0.25, help="Operating confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="Matching IoU threshold")
    parser.add_argument("--json-output", type=Path, default=None, help="Write full report JSON here")
    parser.add_argument("--sweep", action="store_true", help="Run a confidence threshold sweep")
    parser.add_argument("--render-errors", action="store_true", help="Render an error image sheet")
    parser.add_argument("--error-dir", type=Path, default=None, help="Directory for rendered error images")
    parser.add_argument("--max-error-images", type=int, default=40)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gt = load_gt(args.data, args.split)
    predictions = load_predictions(args.npz)
    logger.info("Loaded %d GT images / %d prediction records", len(gt), len(predictions))

    report = evaluate_split(predictions, gt, conf_threshold=args.conf, iou_threshold=args.iou)
    report["split"] = args.split
    report["npz"] = str(args.npz)
    if args.sweep:
        report["threshold_sweep"] = threshold_sweep(predictions, gt, iou_threshold=args.iou)

    print(json.dumps(report, indent=2))

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote report to %s", args.json_output)

    if args.render_errors:
        error_dir = args.error_dir or (args.npz.parent / f"errors_{args.split}")
        render_error_sheet(predictions, gt, error_dir, args.conf, args.iou, args.max_error_images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
