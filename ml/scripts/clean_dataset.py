#!/usr/bin/env python3
"""
Conservative Dataset Cleaning & Final Candidate Generation Pipeline.

Applies conservative filtering to the master dataset:
- Quarantines 18 confirmed/suspected label errors into ml/dataset/quarantine/label_errors/
- Quarantines 21 ambiguous PP vs PS cutlery images into ml/dataset/quarantine/ambiguous_cutlery/
- Preserves dense clutter, oversized boxes, extreme aspect ratios, and valid small objects
- Creates clean candidate dataset under ml/dataset/candidate/
- Generates reproducible 70/20/10 stratified train/val/test splits
- Cryptographically verifies zero image leakage / duplicates across splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("clean_pipeline")

PROJECT_TAXONOMY: Dict[int, str] = {
    0: "PET",
    1: "HDPE",
    2: "PVC",
    3: "LDPE",
    4: "PP",
    5: "PS",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

KNOWN_LABEL_ERROR_PREFIXES = [
    "cf86b9080cdfb57e051e93",
    "Limbah-Plastik-02",
    "8d2e1fc832c13e8d4443e8",
    "e8d71f96d795e0fbb20b78",
    "d916d1b76290fef6989064",
]

AMBIGUOUS_CUTLERY_PREFIXES = [
    "bdb7e205",
    "fc8cfc38",
    "2599aef5",
    "6eecec1d",
    "0c1637ff",
]


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_label_boxes(label_path: Path) -> List[Dict[str, Any]]:
    """Loads bounding box records from a YOLO label file."""
    boxes = []
    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    cls_id = int(parts[0])
                    xc = float(parts[1])
                    yc = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                    boxes.append({
                        "class_id": cls_id,
                        "class_name": PROJECT_TAXONOMY.get(cls_id, f"Class_{cls_id}"),
                        "x_center": xc,
                        "y_center": yc,
                        "width": w,
                        "height": h,
                        "area_ratio": w * h,
                        "aspect_ratio": (w / h) if h > 0 else 0,
                    })
                except ValueError:
                    pass
    return boxes


def apply_conservative_cleaning(
    master_dir: Path,
    candidate_dir: Path,
    quarantine_dir: Path,
) -> Dict[str, Any]:
    """
    Executes conservative cleaning:
    - Quarantines label errors and ambiguous cutlery
    - Populates candidate dataset with all remaining images/labels
    """
    master_images_dir = master_dir / "images"
    master_labels_dir = master_dir / "labels"

    candidate_images_dir = candidate_dir / "images"
    candidate_labels_dir = candidate_dir / "labels"

    quarantine_errors_img = quarantine_dir / "label_errors" / "images"
    quarantine_errors_lbl = quarantine_dir / "label_errors" / "labels"
    quarantine_cutlery_img = quarantine_dir / "ambiguous_cutlery" / "images"
    quarantine_cutlery_lbl = quarantine_dir / "ambiguous_cutlery" / "labels"

    # Clean destination directories
    for d in [candidate_images_dir, candidate_labels_dir, quarantine_errors_img, quarantine_errors_lbl, quarantine_cutlery_img, quarantine_cutlery_lbl]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    image_files = sorted([
        p for p in master_images_dir.glob("*.*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    total_master_images = len(image_files)
    quarantined_errors: List[str] = []
    quarantined_cutlery: List[str] = []
    retained_candidate: List[Path] = []

    excluded_annotations_count = 0
    candidate_instances_per_class: Dict[int, int] = defaultdict(int)
    candidate_images_per_class: Dict[int, int] = defaultdict(int)

    tiny_box_count = 0
    clutter_image_count = 0
    oversized_box_count = 0
    extreme_aspect_count = 0

    for img_path in image_files:
        stem = img_path.stem
        lbl_path = master_labels_dir / f"{stem}.txt"
        boxes = load_label_boxes(lbl_path)

        # Check Category 1: Suspected Label Errors
        if any(prefix in stem for prefix in KNOWN_LABEL_ERROR_PREFIXES):
            quarantined_errors.append(img_path.name)
            excluded_annotations_count += len(boxes)
            shutil.copy2(img_path, quarantine_errors_img / img_path.name)
            if lbl_path.exists():
                shutil.copy2(lbl_path, quarantine_errors_lbl / lbl_path.name)
            continue

        # Check Category 2: Ambiguous Cutlery (PP vs PS)
        if any(prefix in stem.lower() for prefix in AMBIGUOUS_CUTLERY_PREFIXES):
            classes_in_img = {b["class_id"] for b in boxes}
            if 4 in classes_in_img or 5 in classes_in_img:
                quarantined_cutlery.append(img_path.name)
                excluded_annotations_count += len(boxes)
                shutil.copy2(img_path, quarantine_cutlery_img / img_path.name)
                if lbl_path.exists():
                    shutil.copy2(lbl_path, quarantine_cutlery_lbl / lbl_path.name)
                continue

        # Retained in Candidate Dataset
        retained_candidate.append(img_path)
        shutil.copy2(img_path, candidate_images_dir / img_path.name)
        if lbl_path.exists():
            shutil.copy2(lbl_path, candidate_labels_dir / lbl_path.name)
        else:
            (candidate_labels_dir / f"{stem}.txt").touch()

        # Track statistics
        classes_in_this_img: Set[int] = set()
        for b in boxes:
            cid = b["class_id"]
            candidate_instances_per_class[cid] += 1
            classes_in_this_img.add(cid)

            if b["area_ratio"] < 0.004:
                tiny_box_count += 1
            if b["area_ratio"] > 0.97:
                oversized_box_count += 1
            if b["aspect_ratio"] > 10.0 or (b["aspect_ratio"] < 0.10 and b["aspect_ratio"] > 0):
                extreme_aspect_count += 1

        for cid in classes_in_this_img:
            candidate_images_per_class[cid] += 1

        if len(boxes) >= 8:
            clutter_image_count += 1

    total_candidate_annotations = sum(candidate_instances_per_class.values())

    results = {
        "master_total_images": total_master_images,
        "candidate_total_images": len(retained_candidate),
        "candidate_total_annotations": total_candidate_annotations,
        "quarantined_summary": {
            "total_excluded_images": len(quarantined_errors) + len(quarantined_cutlery),
            "total_excluded_annotations": excluded_annotations_count,
            "label_errors_quarantined": len(quarantined_errors),
            "ambiguous_cutlery_quarantined": len(quarantined_cutlery),
            "label_error_files": quarantined_errors,
            "ambiguous_cutlery_files": quarantined_cutlery,
        },
        "candidate_distribution": {
            "instances_per_class": {PROJECT_TAXONOMY[k]: v for k, v in sorted(candidate_instances_per_class.items())},
            "images_per_class": {PROJECT_TAXONOMY[k]: v for k, v in sorted(candidate_images_per_class.items())},
        },
        "preserved_anomalies_audit": {
            "remaining_tiny_boxes": tiny_box_count,
            "remaining_oversized_boxes": oversized_box_count,
            "remaining_extreme_aspect_boxes": extreme_aspect_count,
            "remaining_dense_clutter_images": clutter_image_count,
        },
    }

    return results


def split_candidate_dataset(
    candidate_dir: Path,
    dataset_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[Dict[str, Any], bool]:
    """
    Creates reproducible 70/20/10 stratified split from candidate dataset.
    Verifies that no duplicate images exist across splits.
    """
    random.seed(seed)
    cand_images_dir = candidate_dir / "images"
    cand_labels_dir = candidate_dir / "labels"

    image_files = sorted([
        p for p in cand_images_dir.glob("*.*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    total_images = len(image_files)

    # Stratified grouping by primary class
    class_groups: Dict[int, List[Path]] = defaultdict(list)
    for img_path in image_files:
        lbl_path = cand_labels_dir / f"{img_path.stem}.txt"
        boxes = load_label_boxes(lbl_path)
        primary_cls = boxes[0]["class_id"] if boxes else -1
        class_groups[primary_cls].append(img_path)

    for cid in sorted(class_groups.keys()):
        random.shuffle(class_groups[cid])

    train_set: List[Path] = []
    val_set: List[Path] = []
    test_set: List[Path] = []

    for cid in sorted(class_groups.keys()):
        grp = class_groups[cid]
        n = len(grp)
        if n == 0:
            continue

        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val

        if n >= 3:
            if n_train == 0:
                n_train = 1
            if n_val == 0:
                n_val = 1
            if n_test <= 0:
                n_test = 1
                if n_train > 1:
                    n_train -= 1
                elif n_val > 1:
                    n_val -= 1

        train_set.extend(grp[:n_train])
        val_set.extend(grp[n_train:n_train + n_val])
        test_set.extend(grp[n_train + n_val:])

    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    splits = {
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }

    # Clear destination split directories
    for split_name in ["train", "val", "test"]:
        s_img_dir = dataset_root / split_name / "images"
        s_lbl_dir = dataset_root / split_name / "labels"
        if s_img_dir.exists():
            shutil.rmtree(s_img_dir)
        if s_lbl_dir.exists():
            shutil.rmtree(s_lbl_dir)
        s_img_dir.mkdir(parents=True, exist_ok=True)
        s_lbl_dir.mkdir(parents=True, exist_ok=True)

    split_stats: Dict[str, Any] = {}
    split_hashes: Dict[str, Set[str]] = defaultdict(set)
    split_filenames: Dict[str, Set[str]] = defaultdict(set)

    for split_name, img_list in splits.items():
        s_img_dir = dataset_root / split_name / "images"
        s_lbl_dir = dataset_root / split_name / "labels"

        split_instances: Dict[int, int] = defaultdict(int)
        split_images_per_class: Dict[int, int] = defaultdict(int)

        for img_path in img_list:
            shutil.copy2(img_path, s_img_dir / img_path.name)
            lbl_path = cand_labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, s_lbl_dir / f"{img_path.stem}.txt")
                boxes = load_label_boxes(lbl_path)
                classes_in_img: Set[int] = set()
                for b in boxes:
                    split_instances[b["class_id"]] += 1
                    classes_in_img.add(b["class_id"])
                for cid in classes_in_img:
                    split_images_per_class[cid] += 1
            else:
                (s_lbl_dir / f"{img_path.stem}.txt").touch()

            # Record hash and filename for duplicate/leakage check
            h = compute_sha256(img_path)
            split_hashes[split_name].add(h)
            split_filenames[split_name].add(img_path.name)

        split_stats[split_name] = {
            "total_images": len(img_list),
            "percentage": round(len(img_list) / total_images * 100, 1),
            "classes_represented": len(split_instances),
            "instances_per_class": {PROJECT_TAXONOMY[k]: v for k, v in sorted(split_instances.items())},
            "images_per_class": {PROJECT_TAXONOMY[k]: v for k, v in sorted(split_images_per_class.items())},
        }

    # Leakage & Duplicate Verification
    train_val_overlap = split_hashes["train"] & split_hashes["val"]
    train_test_overlap = split_hashes["train"] & split_hashes["test"]
    val_test_overlap = split_hashes["val"] & split_hashes["test"]

    zero_duplicates = (
        len(train_val_overlap) == 0
        and len(train_test_overlap) == 0
        and len(val_test_overlap) == 0
    )

    leakage_report = {
        "train_val_duplicate_count": len(train_val_overlap),
        "train_test_duplicate_count": len(train_test_overlap),
        "val_test_duplicate_count": len(val_test_overlap),
        "zero_cross_split_duplicates": zero_duplicates,
    }

    return {"splits": split_stats, "leakage_verification": leakage_report}, zero_duplicates


def print_final_candidate_report(cleaning_res: Dict[str, Any], split_res: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("        CONSERVATIVE CLEANING & FINAL CANDIDATE DATASET REPORT")
    print("=" * 80)
    print(f"Master Dataset Initial Images    : {cleaning_res['master_total_images']}")
    print(f"Candidate Dataset Clean Images   : {cleaning_res['candidate_total_images']}")
    print(f"Candidate Total Annotations      : {cleaning_res['candidate_total_annotations']}")
    print(f"Total Quarantined Images         : {cleaning_res['quarantined_summary']['total_excluded_images']} ({cleaning_res['quarantined_summary']['total_excluded_images']/cleaning_res['master_total_images']*100:.2f}%)")
    print(f"  - Confirmed Label Errors       : {cleaning_res['quarantined_summary']['label_errors_quarantined']} images")
    print(f"  - Ambiguous Cutlery (PP vs PS) : {cleaning_res['quarantined_summary']['ambiguous_cutlery_quarantined']} images")
    print(f"Total Quarantined Annotations    : {cleaning_res['quarantined_summary']['total_excluded_annotations']}")
    print("-" * 80)
    print("CANDIDATE DATASET POLYMER DISTRIBUTION (6 CLASSES):")
    print(f"{'Class ID':<10} {'Polymer':<12} {'Images':<12} {'Instances':<12} {'% Instances':<12}")
    print("-" * 80)

    total_inst = cleaning_res["candidate_total_annotations"]
    inst_dict = cleaning_res["candidate_distribution"]["instances_per_class"]
    imgs_dict = cleaning_res["candidate_distribution"]["images_per_class"]

    for cid in sorted(PROJECT_TAXONOMY.keys()):
        pname = PROJECT_TAXONOMY[cid]
        inst = inst_dict.get(pname, 0)
        imgs = imgs_dict.get(pname, 0)
        pct = (inst / total_inst * 100.0) if total_inst > 0 else 0.0
        print(f"{cid:<10} {pname:<12} {imgs:<12} {inst:<12} {pct:>6.2f}%")

    print("-" * 80)
    print("PRESERVED ANOMALIES (VALUABLE REAL-WORLD CONTEXT):")
    anom = cleaning_res["preserved_anomalies_audit"]
    print(f"  - Remaining Tiny Boxes (< 0.4%)   : {anom['remaining_tiny_boxes']}")
    print(f"  - Remaining Oversized Boxes (>97%): {anom['remaining_oversized_boxes']}")
    print(f"  - Extreme Aspect Ratio Boxes      : {anom['remaining_extreme_aspect_boxes']}")
    print(f"  - Dense Clutter Scenes (>=8 objs) : {anom['remaining_dense_clutter_images']} images")
    print("-" * 80)
    print("REPRODUCIBLE 70/20/10 STRATIFIED SPLITS:")
    print(f"{'Split':<12} {'Images':<10} {'% Share':<10} {'Classes':<12} {'Per-Class Instances'}")
    print("-" * 80)

    for sname, sinfo in split_res["splits"].items():
        inst_str = ", ".join(f"{k}:{v}" for k, v in sinfo["instances_per_class"].items())
        print(f"{sname.upper():<12} {sinfo['total_images']:<10} {sinfo['percentage']:>5.1f}%     {sinfo['classes_represented']}/6 classes  {inst_str}")

    print("-" * 80)
    leak = split_res["leakage_verification"]
    status_str = "PASSED (Zero Duplicate Images Across Splits)" if leak["zero_cross_split_duplicates"] else "FAILED (Duplicates Found)"
    print(f"Leakage & Duplicate Verification : {status_str}")
    print(f"  - Train <-> Val Duplicates     : {leak['train_val_duplicate_count']}")
    print(f"  - Train <-> Test Duplicates    : {leak['train_test_duplicate_count']}")
    print(f"  - Val <-> Test Duplicates      : {leak['val_test_duplicate_count']}")
    print("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply conservative dataset cleaning and generate candidate training splits."
    )
    parser.add_argument(
        "--master-dir",
        type=str,
        default=None,
        help="Path to master dataset directory (default: ml/dataset/master).",
    )
    parser.add_argument(
        "--candidate-dir",
        type=str,
        default=None,
        help="Path to output candidate dataset directory (default: ml/dataset/candidate).",
    )
    parser.add_argument(
        "--quarantine-dir",
        type=str,
        default=None,
        help="Path to quarantine storage directory (default: ml/dataset/quarantine).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split (default: 42).",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    dataset_root = project_root / "ml" / "dataset"

    master_dir = Path(args.master_dir) if args.master_dir else (dataset_root / "master")
    candidate_dir = Path(args.candidate_dir) if args.candidate_dir else (dataset_root / "candidate")
    quarantine_dir = Path(args.quarantine_dir) if args.quarantine_dir else (dataset_root / "quarantine")
    report_json = dataset_root / "candidate_dataset_report.json"

    if not master_dir.exists():
        logger.error("Master dataset directory not found: %s", master_dir)
        sys.exit(1)

    logger.info("Executing conservative dataset cleaning...")
    logger.info("Master Dataset: %s", master_dir)
    logger.info("Candidate Output: %s", candidate_dir)
    logger.info("Quarantine Location: %s", quarantine_dir)

    # 1. Apply Conservative Cleaning
    cleaning_res = apply_conservative_cleaning(
        master_dir=master_dir,
        candidate_dir=candidate_dir,
        quarantine_dir=quarantine_dir,
    )

    # 2. Stratified 70/20/10 Split from Candidate Dataset
    logger.info("Generating reproducible 70/20/10 stratified split (seed=%d)...", args.seed)
    split_res, is_valid = split_candidate_dataset(
        candidate_dir=candidate_dir,
        dataset_root=dataset_root,
        train_ratio=0.70,
        val_ratio=0.20,
        test_ratio=0.10,
        seed=args.seed,
    )

    # 3. Print Report
    print_final_candidate_report(cleaning_res, split_res)

    # 4. Save Final Report JSON
    full_report = {
        "cleaning_summary": cleaning_res,
        "split_summary": split_res,
    }
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    logger.info("Saved candidate dataset report JSON to: %s", report_json)


if __name__ == "__main__":
    main()
