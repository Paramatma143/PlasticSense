#!/usr/bin/env python3
"""Build the human review artifacts for the V2 error review.

Consumes the low-confidence test predictions (.npz) exported by
``export_predictions.py`` and the GT in ``data.yaml``, matches at the frozen
operating point (conf 0.35 / IoU 0.5), and produces:

* ``review_manifest_<split>.csv/.json`` — one row per GT object (plus false
  positives) with image path, GT class, predicted class, confidence, a
  **data-driven** failure category, human review status and proposed action.
* ``contact_sheet_<split>_<conf>.jpg`` — a grid of the rendered error sheets
  with a readable filename strip and per-image GT/pred/error-summary text.

Categories are computed ONLY from match data (never inferred visually):

* ``missed``                                — GT object with no match at IoU>=0.5.
* ``wrong_class:<pair>``                    — GT matched but predicted class != GT
  (subcategory ``pet_hdpe``, ``hdpe_pet``, or ``other``).
* ``false_positive``                        — prediction with no GT match.
* ``small_gt_box`` (flag)                   — matched/missed GT object whose
  normalised area < 0.01 (tiny-distance candidate; cause is human-assigned).

Conditions such as lighting / occlusion / distance / clutter are NOT assigned
automatically; matching error rows are flagged ``requires_manual_review``.

This script only writes audit artifacts under ``ml/audit_v3``. It never edits
labels, never modifies the V2 dataset, and never runs training.
"""

from __future__ import annotations

import argparse
import json
import yaml
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import cv2
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}
CONF = 0.35
IOU = 0.5
SMALL_GT_AREA = 0.01

# --------------------------------------------------------------------------- #
# Data loading (mirrors eval_detailed.py)
# --------------------------------------------------------------------------- #
def load_gt(data_yaml: Path, split: str) -> Dict[str, List[Tuple[int, float, float, float, float]]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"]) if Path(cfg["path"]).is_absolute() else (data_yaml.parent / cfg["path"]).resolve()
    images_dir = root / cfg[split]
    labels_dir = images_dir.parent / "labels"
    gt: Dict[str, List[Tuple[int, float, float, float, float]]] = {}
    for image in sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        label = labels_dir / f"{image.stem}.txt"
        boxes = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                boxes.append(tuple([int(parts[0])] + [float(v) for v in parts[1:]]))
        gt[str(image)] = boxes
    return gt


def load_predictions(npz_path: Path) -> List[Dict[str, Any]]:
    return list(np.load(npz_path, allow_pickle=True)["records"])


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Manifest rows
# --------------------------------------------------------------------------- #
def build_rows(
    predictions: List[Dict[str, Any]],
    gt: Dict[str, List[Tuple[int, float, float, float, float]]],
    conf: float,
    iou_threshold: float,
) -> List[Dict[str, Any]]:
    pred_by_image = {str(r["image"]): r for r in predictions}

    def gt_pixel_xyxy(box, w, h):
        cls, xc, yc, wd, ht = box
        return cls, (xc - wd / 2) * w, (yc - ht / 2) * h, (xc + wd / 2) * w, (yc + ht / 2) * h

    rows: List[Dict[str, Any]] = []

    for image, boxes in gt.items():
        record = pred_by_image.get(image)
        width = float(record["width"]) if record else 1000.0
        height = float(record["height"]) if record else 1000.0

        preds: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        if record:
            for (x1, y1, x2, y2), pc, ci in zip(record["boxes_xyxy"], record["confidences"], record["class_ids"]):
                if pc >= conf:
                    cls_pix = (float(x1), float(y1), float(x2), float(y2))
                    preds.append((int(ci), float(pc), cls_pix))

        gt_xyxy = [gt_pixel_xyxy(b, width, height) for b in boxes]
        preds.sort(key=lambda p: p[1], reverse=True)
        used_gt = [False] * len(gt_xyxy)
        used_pred = [False] * len(preds)

        # Greedy one-to-one matching (desc confidence), identical to eval_detailed.
        match: Dict[int, int] = {}  # gt_index -> pred_index
        for pi, (_pc, _pcc, pbox) in enumerate(preds):
            best_gi, best_iou = -1, iou_threshold
            for gi, (_gc, gx1, gy1, gx2, gy2) in enumerate(gt_xyxy):
                if used_gt[gi]:
                    continue
                score = iou(pbox, (gx1, gy1, gx2, gy2))
                if score >= best_iou:
                    best_iou, best_gi = score, gi
            if best_gi >= 0:
                used_gt[best_gi] = True
                used_pred[pi] = True
                match[best_gi] = pi

        # One row per GT object.
        for gi, (gcls, gx1, gy1, gx2, gy2) in enumerate(gt_xyxy):
            garea = (gx2 - gx1) * (gy2 - gy1) / (width * height)
            small = garea < SMALL_GT_AREA
            if gi in match:
                pcls_, pconf, _ = preds[match[gi]]
                category = "ok"
                if pcls_ != gcls:
                    pair = (CLASS_NAMES[gcls], CLASS_NAMES[pcls_])
                    direction = f"{pair[0]}->{pair[1]}"
                    if set(pair) == {"PET", "HDPE"}:
                        category = f"wrong_class:pet_hdpe:{direction}"
                    else:
                        category = f"wrong_class:other:{direction}"
                else:
                    sub = ""
            else:
                pcls_, pconf = None, None
                category = "missed" if not small else "missed:small_gt_box"
                sub = "small_gt_box" if small else ""
            rows.append({
                "image": image,
                "gt_class": CLASS_NAMES[gcls],
                "gt_class_id": gcls,
                "gt_area_norm": round(garea, 5),
                "pred_class": CLASS_NAMES.get(pcls_) if pcls_ is not None else None,
                "pred_class_id": pcls_,
                "pred_confidence": round(pconf, 4) if pconf is not None else None,
                "category": category,
                "subcategory": sub,
                "human_review_status": "unreviewed",
                "requires_manual_review": category != "ok",
                "proposed_action": (),
                "notes": "",
            })

        # False positive rows (predictions with no GT match).
        for pi, (pcls_, pconf, _) in enumerate(preds):
            if used_pred[pi]:
                continue
            rows.append({
                "image": image,
                "gt_class": None,
                "gt_class_id": None,
                "gt_area_norm": None,
                "pred_class": CLASS_NAMES[pcls_],
                "pred_class_id": pcls_,
                "pred_confidence": round(pconf, 4),
                "category": "false_positive",
                "subcategory": "",
                "human_review_status": "unreviewed",
                "requires_manual_review": True,
                "proposed_action": (),
                "notes": "",
            })
    return rows


def default_proposed_actions(row: Dict[str, Any]) -> str:
    if row["category"] == "false_positive":
        return "Review crop; if not plastic, add as negative/background example in V3."
    if row["category"].startswith("wrong_class"):
        return "Verify GT label against the box; if correct, add a similar reviewed sample (and a same-object near-dup note) to V3."
    if row["category"] == "ok":
        return "No action (correctly detected & classified)."
    if row["category"] == "missed:small_gt_box":
        return "Small object; check if distance/border artifact. Add distant/portable-sized reviewed samples if genuine."
    return "Missed detection; check for occlusion/clutter/lighting. Add a reviewed sample of this object/scene to V3 if valid."


def categorise_rows(rows: List[Dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        counts[row["category"]] += 1
    return counts


# --------------------------------------------------------------------------- #
# Contact sheet
# --------------------------------------------------------------------------- #
def _draw_text(canvas, text, org, font, scale, color, thickness=1):
    cv2.putText(canvas, text, org, font, scale, color, thickness, cv2.LINE_AA)


def per_image_summary(rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    summary: Dict[str, List[str]] = {}
    for row in rows:
        name = row["image"]
        if row["category"] == "ok":
            continue
        if row["pred_class"] and row["gt_class"]:
            txt = f"GT {row['gt_class']} -> PRED {row['pred_class']} {row['pred_confidence']:.2f}"
        elif row["pred_class"]:
            txt = f"FP {row['pred_class']} {row['pred_confidence']:.2f}"
        else:
            txt = f"MISSED {row['gt_class']} (area {row['gt_area_norm']})"
        summary.setdefault(name, []).append(f"{row['category']}: {txt}")
    return summary


def render_contact_sheet(
    error_image_paths: List[str],
    summary: Dict[str, List[str]],
    out_path: Path,
    cols: int = 4,
    cell_w: int = 380,
    cell_h: int = 320,
) -> int:
    if not error_image_paths:
        return 0
    thumb_w, thumb_h = cell_w - 24, cell_h - 64
    header_h = cell_h - thumb_h
    canvas_h = (len(error_image_paths) // cols + min(len(error_image_paths) % cols, 1)) * cell_h + 24
    canvas = np.full((canvas_h, cols * cell_w + 24, 3), 22, dtype=np.uint8)

    for idx, img_path in enumerate(error_image_paths):
        img = cv2.imread(img_path)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = min(thumb_w / iw, thumb_h / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        thumb = cv2.resize(img, (nw, nh))

        col = idx % cols
        row = idx // cols
        x0 = 12 + col * cell_w
        y0 = 12 + row * cell_h

        header = np.full((header_h, cell_w, 3), 34, dtype=np.uint8)
        stem = Path(img_path).stem[:46]
        _draw_text(header, stem, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        for i, line in enumerate(summary.get(img_path, ["(no error summary)"])):
            color = (60, 220, 120) if not line.startswith("MISSED") else (80, 80, 240)
            if i > 2:
                break
            _draw_text(header, line, (6, 16 + 18 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

        canvas[y0:y0 + header_h, x0:x0 + cell_w] = header
        tx = x0 + (cell_w - nw) // 2
        ty = y0 + header_h + (thumb_h - nh) // 2
        canvas[ty:ty + nh, tx:tx + nw] = thumb

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return len(error_image_paths)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build V2 error-review artifacts (contact sheet + manifest).")
    ap.add_argument("--npz", type=Path, default=Path("ml/runs/predictions_v2_test.npz"))
    ap.add_argument("--data", type=Path, default=Path("ml/dataset_v2/data.yaml"))
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--iou", type=float, default=IOU)
    ap.add_argument("--error-dir", type=Path, default=Path("ml/runs/errors_v2_test_f035"))
    ap.add_argument("--out", type=Path, default=Path("ml/audit_v3"))
    args = ap.parse_args()

    gt = load_gt(args.data, args.split)
    preds = load_predictions(args.npz)
    rows = build_rows(preds, gt, args.conf, args.iou)
    for row in rows:
        row["proposed_action"] = default_proposed_actions(row)

    csv_path = args.out / f"review_manifest_{args.split}.csv"
    json_path = args.out / f"review_manifest_{args.split}.json"
    fields = [
        "image", "gt_class", "gt_class_id", "gt_area_norm", "pred_class",
        "pred_class_id", "pred_confidence", "category", "subcategory",
        "human_review_status", "requires_manual_review", "proposed_action", "notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({
            "split": args.split,
            "conf": args.conf,
            "iou": args.iou,
            "counts": dict(categorise_rows(rows)),
            "rows": rows,
        }, handle, indent=2)

    summary = per_image_summary(rows)
    # Reuse the already-rendered error sheets.
    sheets = [str(p) for p in args.error_dir.glob("*.jpg") if p.is_file()]
    written = render_contact_sheet(sheets, summary, args.out / f"contact_sheet_{args.split}_c{int(args.conf*100)}.jpg")

    print(json.dumps({
        "manifest_csv": str(csv_path),
        "manifest_json": str(json_path),
        "rows": len(rows),
        "categories": dict(categorise_rows(rows)),
        "contact_sheet": f"contact_sheet_{args.split}_c{int(args.conf*100)}.jpg" if written else None,
        "error_sheets_used": written,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())