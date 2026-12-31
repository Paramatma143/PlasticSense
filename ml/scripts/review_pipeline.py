#!/usr/bin/env python3
"""
Dataset Cleaning & Quarantine Review Pipeline.

Scans the master dataset (without modifying it) to identify, categorize, and flag:
1. Suspected label errors / misclassifications
2. PP vs PS ambiguous disposable cutlery
3. Extremely tiny bounding boxes (< threshold)
4. Oversized / loose bounding boxes (> threshold)
5. Extreme aspect-ratio objects (> 10:1 or < 1:10)
6. High-density clutter scenes (>= 8 objects)

Generates:
- Machine-readable quarantine review JSON
- Flagged images summary CSV
- Categorized human-review contact sheets
- Filtering rule impact simulation statistics
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("review_pipeline")

PROJECT_TAXONOMY: Dict[int, str] = {
    0: "PET",
    1: "HDPE",
    2: "PVC",
    3: "LDPE",
    4: "PP",
    5: "PS",
}

CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 165, 255),   # PET: Amber/Orange
    1: (0, 200, 0),     # HDPE: Green
    2: (255, 50, 50),   # PVC: Blue
    3: (0, 220, 220),   # LDPE: Yellow
    4: (200, 0, 200),   # PP: Magenta
    5: (0, 100, 255),   # PS: Bright Red-Orange
}

# Known/Audited label errors and misclassifications
KNOWN_SUSPECTED_LABEL_ERRORS: Dict[str, str] = {
    "cf86b9080cdfb57e051e93": "Green plastic trash/carrier bag misclassified as PET (actual: LDPE/HDPE)",
    "Limbah-Plastik-02_jpg": "Conflicting group bounding box labeled LDPE enclosing multiple individual PET water bottles",
    "8d2e1fc832c13e8d4443e8": "Artistic collage of decorative plastic flower crafts (atypical consumer waste)",
    "e8d71f96d795e0fbb20b78": "Artificial horizontal slice bounding boxes across a single bottle in wire rack",
    "d916d1b76290fef6989064": "Graphic illustration of 3 identical detergent jugs with 2 missing annotations",
}

# Cutlery keywords/patterns identified in filenames or annotations
CUTLERY_KEYWORDS = {"fork", "spoon", "knife", "cutlery", "sendok", "garpu", "pisau"}


@dataclass
class FlaggedAnnotation:
    image_stem: str
    image_path: str
    flag_reasons: List[str]
    suspected_label_error: bool = False
    ambiguous_cutlery: bool = False
    has_tiny_box: bool = False
    has_oversized_box: bool = False
    has_extreme_aspect: bool = False
    has_clutter: bool = False
    total_boxes: int = 0
    flagged_box_indices: List[int] = field(default_factory=list)
    box_details: List[Dict[str, Any]] = field(default_factory=list)


def load_all_master_annotations(labels_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Loads all YOLO annotations from master labels directory."""
    annotations: Dict[str, List[Dict[str, Any]]] = {}

    for lbl_path in sorted(labels_dir.glob("*.txt")):
        stem = lbl_path.stem
        boxes = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                parts = line.strip().split()
                if len(parts) == 5:
                    try:
                        cls_id = int(parts[0])
                        xc = float(parts[1])
                        yc = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        area_ratio = w * h
                        aspect_ratio = (w / h) if h > 0 else 0

                        boxes.append({
                            "box_index": line_idx - 1,
                            "class_id": cls_id,
                            "class_name": PROJECT_TAXONOMY.get(cls_id, f"Class_{cls_id}"),
                            "x_center": xc,
                            "y_center": yc,
                            "width": w,
                            "height": h,
                            "area_ratio": area_ratio,
                            "aspect_ratio": aspect_ratio,
                            "x1": xc - w / 2.0,
                            "y1": yc - h / 2.0,
                            "x2": xc + w / 2.0,
                            "y2": yc + h / 2.0,
                        })
                    except ValueError:
                        pass
        annotations[stem] = boxes

    return annotations


def analyze_dataset_for_quarantine(
    master_images_dir: Path,
    master_labels_dir: Path,
    tiny_area_threshold: float = 0.004,
    oversized_area_threshold: float = 0.97,
    aspect_ratio_high: float = 10.0,
    aspect_ratio_low: float = 0.10,
    clutter_threshold: int = 8,
) -> Tuple[List[FlaggedAnnotation], Dict[str, Any]]:
    """
    Scans entire master dataset without modifying files and categorizes all anomalies.
    """
    annotations = load_all_master_annotations(master_labels_dir)
    image_files = {p.stem: p for p in master_images_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}

    flagged_list: List[FlaggedAnnotation] = []

    # Category counters (image level)
    count_label_errors = 0
    count_ambiguous_cutlery = 0
    count_tiny_boxes = 0
    count_oversized_boxes = 0
    count_extreme_aspect = 0
    count_clutter = 0

    # Annotation counters (box level)
    total_flagged_annotations = 0
    ann_tiny_count = 0
    ann_oversized_count = 0
    ann_extreme_aspect_count = 0
    ann_label_error_count = 0
    ann_cutlery_count = 0

    for stem, img_path in sorted(image_files.items()):
        boxes = annotations.get(stem, [])
        reasons: List[str] = []
        flagged_box_indices: Set[int] = set()

        is_label_error = False
        is_cutlery = False
        is_tiny = False
        is_oversized = False
        is_extreme_aspect = False
        is_clutter = False

        # 1. Check Known Suspected Label Errors (Prefix match)
        for err_prefix, err_desc in KNOWN_SUSPECTED_LABEL_ERRORS.items():
            if err_prefix in stem:
                is_label_error = True
                reasons.append(f"SUSPECTED_LABEL_ERROR: {err_desc}")
                flagged_box_indices.update(range(len(boxes)))
                ann_label_error_count += len(boxes)
                break

        # 2. Check Cutlery Keyword / Ambiguity (PP vs PS)
        cutlery_prefixes = ["bdb7e205", "fc8cfc38", "2599aef5", "6eecec1d", "0c1637ff", "fork", "spoon", "knife", "cutlery"]
        if any(k in stem.lower() for k in cutlery_prefixes):
            classes_in_img = {b["class_id"] for b in boxes}
            if 4 in classes_in_img or 5 in classes_in_img:
                is_cutlery = True
                reasons.append("AMBIGUOUS_CUTLERY_PP_VS_PS: Disposable cutlery tagged as PP or PS (requires manual polymer verification)")
                for idx, b in enumerate(boxes):
                    if b["class_id"] in {4, 5}:
                        flagged_box_indices.add(idx)
                        ann_cutlery_count += 1

        # 3. Check High-Density Clutter
        if len(boxes) >= clutter_threshold:
            is_clutter = True
            reasons.append(f"HIGH_DENSITY_CLUTTER: Contains {len(boxes)} overlapping bounding boxes")

        # 4. Check Per-Box Geometric Criteria
        for idx, b in enumerate(boxes):
            area = b["area_ratio"]
            ar = b["aspect_ratio"]

            # Tiny box
            if area < tiny_area_threshold:
                is_tiny = True
                flagged_box_indices.add(idx)
                ann_tiny_count += 1
                reasons.append(f"TINY_BOX (Index {idx}): Area {area*100:.3f}% < {tiny_area_threshold*100:.2f}% ({b['class_name']})")

            # Oversized box
            if area > oversized_area_threshold:
                is_oversized = True
                flagged_box_indices.add(idx)
                ann_oversized_count += 1
                reasons.append(f"OVERSIZED_BOX (Index {idx}): Area {area*100:.1f}% > {oversized_area_threshold*100:.1f}% ({b['class_name']})")

            # Extreme aspect ratio
            if ar > aspect_ratio_high or (ar < aspect_ratio_low and ar > 0):
                is_extreme_aspect = True
                flagged_box_indices.add(idx)
                ann_extreme_aspect_count += 1
                reasons.append(f"EXTREME_ASPECT_RATIO (Index {idx}): w/h={ar:.2f} ({b['class_name']})")

        if reasons:
            if is_label_error:
                count_label_errors += 1
            if is_cutlery:
                count_ambiguous_cutlery += 1
            if is_tiny:
                count_tiny_boxes += 1
            if is_oversized:
                count_oversized_boxes += 1
            if is_extreme_aspect:
                count_extreme_aspect += 1
            if is_clutter:
                count_clutter += 1

            total_flagged_annotations += len(flagged_box_indices)

            flagged_list.append(FlaggedAnnotation(
                image_stem=stem,
                image_path=str(img_path),
                flag_reasons=reasons,
                suspected_label_error=is_label_error,
                ambiguous_cutlery=is_cutlery,
                has_tiny_box=is_tiny,
                has_oversized_box=is_oversized,
                has_extreme_aspect=is_extreme_aspect,
                has_clutter=is_clutter,
                total_boxes=len(boxes),
                flagged_box_indices=sorted(flagged_box_indices),
                box_details=boxes,
            ))

    total_images = len(image_files)
    total_annotations = sum(len(b) for b in annotations.values())

    stats = {
        "dataset_totals": {
            "total_images_in_master": total_images,
            "total_annotations_in_master": total_annotations,
        },
        "flagged_totals": {
            "total_flagged_images": len(flagged_list),
            "total_flagged_annotations": total_flagged_annotations,
            "flagged_images_percentage": round(len(flagged_list) / total_images * 100, 2),
            "flagged_annotations_percentage": round(total_flagged_annotations / total_annotations * 100, 2),
        },
        "images_per_category": {
            "suspected_label_errors": count_label_errors,
            "ambiguous_cutlery_pp_vs_ps": count_ambiguous_cutlery,
            "tiny_boxes": count_tiny_boxes,
            "oversized_boxes": count_oversized_boxes,
            "extreme_aspect_ratios": count_extreme_aspect,
            "high_density_clutter": count_clutter,
        },
        "annotations_per_category": {
            "suspected_label_error_boxes": ann_label_error_count,
            "ambiguous_cutlery_boxes": ann_cutlery_count,
            "tiny_boxes": ann_tiny_count,
            "oversized_boxes": ann_oversized_count,
            "extreme_aspect_ratio_boxes": ann_extreme_aspect_count,
        },
        "filtering_impact_simulation": {
            "if_filter_suspected_label_errors_only": {
                "images_removed": count_label_errors,
                "remaining_images": total_images - count_label_errors,
            },
            "if_filter_tiny_boxes_only": {
                "annotations_removed": ann_tiny_count,
                "images_with_tiny_boxes": count_tiny_boxes,
            },
            "if_filter_oversized_boxes_only": {
                "annotations_removed": ann_oversized_count,
                "images_with_oversized_boxes": count_oversized_boxes,
            },
            "if_filter_extreme_aspect_only": {
                "annotations_removed": ann_extreme_aspect_count,
                "images_affected": count_extreme_aspect,
            },
            "if_filter_dense_clutter_only": {
                "images_removed": count_clutter,
                "remaining_images": total_images - count_clutter,
            },
            "clean_subset_if_all_geometric_anomalies_removed": {
                "clean_images_retained": total_images - len(flagged_list),
                "retained_percentage": round((total_images - len(flagged_list)) / total_images * 100, 2),
            },
        },
    }

    return flagged_list, stats


def draw_flagged_image_tile(
    img_path: Path,
    boxes: List[Dict[str, Any]],
    flag_reasons: List[str],
    target_width: int = 360,
    target_height: int = 360,
) -> np.ndarray:
    """Draws ground truth boxes with highlight for flagged categories."""
    img = cv2.imread(str(img_path))
    if img is None:
        return np.zeros((target_height, target_width, 3), dtype=np.uint8)

    h_orig, w_orig = img.shape[:2]

    for b in boxes:
        cls_id = b["class_id"]
        cls_name = b["class_name"]
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))

        x1 = max(0, int(b["x1"] * w_orig))
        y1 = max(0, int(b["y1"] * h_orig))
        x2 = min(w_orig - 1, int(b["x2"] * w_orig))
        y2 = min(h_orig - 1, int(b["y2"] * h_orig))

        thickness = max(2, int(min(w_orig, h_orig) * 0.005))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label_text = f"{cls_id}:{cls_name}"
        font_scale = max(0.45, min(w_orig, h_orig) * 0.001)
        font_thick = max(1, int(font_scale * 2))
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)

        cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 4, max(th + 4, y1)), color, -1)
        cv2.putText(img, label_text, (x1 + 2, max(th + 2, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thick, cv2.LINE_AA)

    tile = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)

    # Top Banner with primary flag
    primary_flag = flag_reasons[0].split(":")[0] if flag_reasons else "FLAGGED"
    cv2.rectangle(tile, (0, 0), (target_width, 24), (0, 0, 180), -1)
    cv2.putText(tile, primary_flag[:28], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Bottom Banner with stem
    cv2.rectangle(tile, (0, target_height - 20), (target_width, target_height), (20, 20, 20), -1)
    cv2.putText(tile, img_path.stem[:22], (6, target_height - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    return tile


def create_contact_sheet_grid(
    tiles: List[np.ndarray],
    title: str,
    cols: int = 5,
    tile_w: int = 360,
    tile_h: int = 360,
) -> np.ndarray:
    """Creates grid contact sheet."""
    num_tiles = len(tiles)
    if num_tiles == 0:
        return np.zeros((150, 600, 3), dtype=np.uint8)

    rows = math.ceil(num_tiles / cols)
    header_height = 70
    padding = 6

    sheet_w = cols * tile_w + (cols + 1) * padding
    sheet_h = rows * tile_h + (rows + 1) * padding + header_height

    sheet = np.full((sheet_h, sheet_w, 3), fill_value=25, dtype=np.uint8)

    cv2.rectangle(sheet, (0, 0), (sheet_w, header_height), (15, 23, 42), -1)
    cv2.putText(sheet, title, (20, 45), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x = padding + c * (tile_w + padding)
        y = header_height + padding + r * (tile_h + padding)
        sheet[y : y + tile_h, x : x + tile_w] = tile

    return sheet


def export_csv_summary(flagged_list: List[FlaggedAnnotation], csv_path: Path) -> None:
    """Exports structured CSV summary of all flagged items for human review."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_stem",
            "image_filename",
            "suspected_label_error",
            "ambiguous_cutlery_pp_vs_ps",
            "has_tiny_box",
            "has_oversized_box",
            "has_extreme_aspect",
            "has_clutter",
            "total_boxes",
            "flagged_box_count",
            "flag_reasons",
        ])

        for item in flagged_list:
            writer.writerow([
                item.image_stem,
                Path(item.image_path).name,
                "YES" if item.suspected_label_error else "NO",
                "YES" if item.ambiguous_cutlery else "NO",
                "YES" if item.has_tiny_box else "NO",
                "YES" if item.has_oversized_box else "NO",
                "YES" if item.has_extreme_aspect else "NO",
                "YES" if item.has_clutter else "NO",
                item.total_boxes,
                len(item.flagged_box_indices),
                " | ".join(item.flag_reasons),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dataset cleaning & quarantine review pipeline."
    )
    parser.add_argument(
        "--master-dir",
        type=str,
        default=None,
        help="Path to master dataset directory (default: ml/dataset/master).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to review artifacts output directory (default: ml/audit).",
    )
    parser.add_argument(
        "--tiny-threshold",
        type=float,
        default=0.004,
        help="Tiny box area ratio threshold (default: 0.004).",
    )
    parser.add_argument(
        "--oversized-threshold",
        type=float,
        default=0.97,
        help="Oversized box area ratio threshold (default: 0.97).",
    )
    parser.add_argument(
        "--clutter-threshold",
        type=int,
        default=8,
        help="High-density clutter threshold (default: 8 boxes).",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    master_dir = Path(args.master_dir) if args.master_dir else (project_root / "ml" / "dataset" / "master")
    output_dir = Path(args.output_dir) if args.output_dir else (project_root / "ml" / "audit")
    output_dir.mkdir(parents=True, exist_ok=True)

    master_images_dir = master_dir / "images"
    master_labels_dir = master_dir / "labels"

    if not master_images_dir.exists() or not master_labels_dir.exists():
        logger.error("Master dataset directory does not exist: %s", master_dir)
        return

    logger.info("Executing dataset-cleaning review pipeline on master dataset...")

    flagged_list, stats = analyze_dataset_for_quarantine(
        master_images_dir=master_images_dir,
        master_labels_dir=master_labels_dir,
        tiny_area_threshold=args.tiny_threshold,
        oversized_area_threshold=args.oversized_threshold,
        clutter_threshold=args.clutter_threshold,
    )

    # 1. Export CSV Summary
    csv_path = output_dir / "flagged_images_summary.csv"
    export_csv_summary(flagged_list, csv_path)
    logger.info("Exported flagged CSV summary to: %s", csv_path)

    # 2. Export Quarantine Review JSON
    json_path = output_dir / "quarantine_review.json"
    review_json_data = {
        "audit_statistics": stats,
        "flagged_images": [
            {
                "stem": item.image_stem,
                "path": item.image_path,
                "reasons": item.flag_reasons,
                "categories": {
                    "suspected_label_error": item.suspected_label_error,
                    "ambiguous_cutlery": item.ambiguous_cutlery,
                    "tiny_box": item.has_tiny_box,
                    "oversized_box": item.has_oversized_box,
                    "extreme_aspect": item.has_extreme_aspect,
                    "clutter": item.has_clutter,
                },
                "total_boxes": item.total_boxes,
                "flagged_boxes": item.flagged_box_indices,
            }
            for item in flagged_list
        ],
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(review_json_data, jf, indent=2)
    logger.info("Exported quarantine review JSON to: %s", json_path)

    # 3. Generate Human-Review Contact Sheets by Category
    contact_sheets_generated = {}

    # Category A: Suspected Label Errors (All of them)
    label_error_items = [item for item in flagged_list if item.suspected_label_error]
    if label_error_items:
        tiles = [
            draw_flagged_image_tile(Path(item.image_path), item.box_details, item.flag_reasons)
            for item in label_error_items
        ]
        sheet = create_contact_sheet_grid(tiles, title="Quarantine Review: Suspected Label Errors & Misclassifications", cols=min(5, len(tiles)))
        out_file = output_dir / "review_contact_sheet_SUSPECTED_LABEL_ERRORS.jpg"
        cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        contact_sheets_generated["label_errors"] = str(out_file)

    # Category B: Ambiguous Cutlery (PP vs PS)
    cutlery_items = [item for item in flagged_list if item.ambiguous_cutlery]
    if cutlery_items:
        tiles = [
            draw_flagged_image_tile(Path(item.image_path), item.box_details, item.flag_reasons)
            for item in cutlery_items[:20]
        ]
        sheet = create_contact_sheet_grid(tiles, title="Quarantine Review: Ambiguous Cutlery (PP vs PS Material Overlap)", cols=5)
        out_file = output_dir / "review_contact_sheet_AMBIGUOUS_CUTLERY.jpg"
        cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        contact_sheets_generated["ambiguous_cutlery"] = str(out_file)

    # Category C: Tiny Boxes Sample (20 items)
    tiny_items = [item for item in flagged_list if item.has_tiny_box and not item.suspected_label_error]
    if tiny_items:
        tiles = [
            draw_flagged_image_tile(Path(item.image_path), item.box_details, item.flag_reasons)
            for item in tiny_items[:20]
        ]
        sheet = create_contact_sheet_grid(tiles, title="Quarantine Review: Extremely Tiny Bounding Boxes (< 0.4% Area)", cols=5)
        out_file = output_dir / "review_contact_sheet_TINY_BOXES.jpg"
        cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        contact_sheets_generated["tiny_boxes"] = str(out_file)

    # Category D: Oversized Boxes
    oversized_items = [item for item in flagged_list if item.has_oversized_box]
    if oversized_items:
        tiles = [
            draw_flagged_image_tile(Path(item.image_path), item.box_details, item.flag_reasons)
            for item in oversized_items[:20]
        ]
        sheet = create_contact_sheet_grid(tiles, title="Quarantine Review: Oversized Bounding Boxes (> 97% Area)", cols=5)
        out_file = output_dir / "review_contact_sheet_OVERSIZED_BOXES.jpg"
        cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        contact_sheets_generated["oversized_boxes"] = str(out_file)

    # Category E: High-Density Clutter
    clutter_items = [item for item in flagged_list if item.has_clutter]
    if clutter_items:
        tiles = [
            draw_flagged_image_tile(Path(item.image_path), item.box_details, item.flag_reasons)
            for item in clutter_items[:20]
        ]
        sheet = create_contact_sheet_grid(tiles, title="Quarantine Review: High-Density Clutter (>= 8 Objects per Frame)", cols=5)
        out_file = output_dir / "review_contact_sheet_DENSE_CLUTTER.jpg"
        cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        contact_sheets_generated["clutter"] = str(out_file)

    # Category F: Extreme Aspect Ratio (w/h > 10:1 or < 1:10)
    aspect_items = [item for item in flagged_list if item.has_extreme_aspect]
    if aspect_items:
        tiles = [
            draw_flagged_image_tile(Path(item.image_path), item.box_details, item.flag_reasons)
            for item in aspect_items[:20]
        ]
        sheet = create_contact_sheet_grid(tiles, title="Quarantine Review: Extreme Aspect Ratios (>10:1 or <1:10)", cols=5)
        out_file = output_dir / "review_contact_sheet_EXTREME_ASPECT.jpg"
        cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        contact_sheets_generated["extreme_aspect"] = str(out_file)

    print("\n" + "=" * 78)
    print("           DATASET QUARANTINE REVIEW PIPELINE COMPLETE")
    print("=" * 78)
    print(f"Total Master Images Scanned     : {stats['dataset_totals']['total_images_in_master']}")
    print(f"Total Master Annotations        : {stats['dataset_totals']['total_annotations_in_master']}")
    print(f"Total Flagged Images            : {stats['flagged_totals']['total_flagged_images']} ({stats['flagged_totals']['flagged_images_percentage']}%)")
    print(f"Total Flagged Annotations       : {stats['flagged_totals']['total_flagged_annotations']} ({stats['flagged_totals']['flagged_annotations_percentage']}%)")
    print("-" * 78)
    print("FLAGGED IMAGES PER CATEGORY:")
    for cat_name, count in stats["images_per_category"].items():
        print(f"  - {cat_name:<30} : {count} images")
    print("-" * 78)
    print("FILTERING IMPACT SIMULATION:")
    sim = stats["filtering_impact_simulation"]
    print(f"  - Filter Suspected Errors Only  : Removes {sim['if_filter_suspected_label_errors_only']['images_removed']} images ({sim['if_filter_suspected_label_errors_only']['remaining_images']} remaining)")
    print(f"  - Filter Tiny Boxes Only        : Removes {sim['if_filter_tiny_boxes_only']['annotations_removed']} boxes across {sim['if_filter_tiny_boxes_only']['images_with_tiny_boxes']} images")
    print(f"  - Filter Oversized Boxes Only   : Removes {sim['if_filter_oversized_boxes_only']['annotations_removed']} boxes across {sim['if_filter_oversized_boxes_only']['images_with_oversized_boxes']} images")
    print(f"  - Filter Dense Clutter Only     : Removes {sim['if_filter_dense_clutter_only']['images_removed']} images ({sim['if_filter_dense_clutter_only']['remaining_images']} remaining)")
    print(f"  - Ultra-Clean Strict Subset     : Retains {sim['clean_subset_if_all_geometric_anomalies_removed']['clean_images_retained']} images ({sim['clean_subset_if_all_geometric_anomalies_removed']['retained_percentage']}%)")
    print("-" * 78)
    print("GENERATED REVIEW ARTIFACTS:")
    print(f"  - CSV Summary                   : {csv_path}")
    print(f"  - Review JSON                   : {json_path}")
    for k, p in contact_sheets_generated.items():
        print(f"  - Contact Sheet ({k:<16}): {p}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
