#!/usr/bin/env python3
"""
Dataset Preparation & Validation Pipeline for AI Recycling System.

Validates image-label integrity, checks bounding box coordinates, generates
detailed statistical reports, detects class imbalance, and executes reproducible
70/20/10 train/val/test splits.

Includes a synthetic sample generator strictly for smoke-testing the pipeline.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml
from PIL import Image, ImageDraw

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("dataset_pipeline")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ValidationReport:
    total_images: int = 0
    annotated_images: int = 0
    missing_labels: int = 0
    corrupt_images: int = 0
    empty_label_images: int = 0
    invalid_bboxes: int = 0
    images_per_class: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    instances_per_class: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    corrupt_files: List[str] = field(default_factory=list)
    missing_label_files: List[str] = field(default_factory=list)
    invalid_bbox_details: List[str] = field(default_factory=list)
    imbalance_warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.corrupt_images == 0 and self.invalid_bboxes == 0 and self.total_images > 0


def load_yaml_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    class_names: Dict[int, str],
    imbalance_ratio_threshold: float = 5.0,
    min_instances_threshold: int = 10,
) -> ValidationReport:
    """
    Scans raw images and labels, validates bounding boxes, formats, and generates reports.
    """
    report = ValidationReport()

    if not raw_images_dir.exists():
        logger.error("Raw images directory does not exist: %s", raw_images_dir)
        return report

    image_files = [
        f for f in raw_images_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    report.total_images = len(image_files)

    if report.total_images == 0:
        logger.warning("No image files found in %s", raw_images_dir)
        return report

    valid_class_ids = set(class_names.keys())

    for img_path in sorted(image_files):
        # 1. Check for corrupt image
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as e:
            report.corrupt_images += 1
            report.corrupt_files.append(f"{img_path.name}: {str(e)}")
            continue

        label_path = raw_labels_dir / f"{img_path.stem}.txt"

        if not label_path.exists():
            report.missing_labels += 1
            report.missing_label_files.append(img_path.name)
            continue

        # 2. Parse and validate label file
        try:
            with open(label_path, "r", encoding="utf-8") as lf:
                lines = [line.strip() for line in lf.readlines() if line.strip()]
        except Exception as e:
            report.corrupt_files.append(f"{label_path.name}: {str(e)}")
            continue

        if not lines:
            report.empty_label_images += 1
            report.annotated_images += 1
            continue

        report.annotated_images += 1
        classes_in_this_image: Set[int] = set()

        for line_num, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                report.invalid_bboxes += 1
                report.invalid_bbox_details.append(
                    f"{label_path.name}:L{line_num} Expected 5 fields, got {len(parts)}: '{line}'"
                )
                continue

            try:
                cls_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
            except ValueError as e:
                report.invalid_bboxes += 1
                report.invalid_bbox_details.append(
                    f"{label_path.name}:L{line_num} Non-numeric value: {e}"
                )
                continue

            # Validate class ID
            if cls_id not in valid_class_ids:
                report.invalid_bboxes += 1
                report.invalid_bbox_details.append(
                    f"{label_path.name}:L{line_num} Unknown class ID {cls_id}. Valid: {sorted(valid_class_ids)}"
                )
                continue

            # Validate coordinate bounds [0.0, 1.0] and positive dimensions
            if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
                report.invalid_bboxes += 1
                report.invalid_bbox_details.append(
                    f"{label_path.name}:L{line_num} Center ({x_center}, {y_center}) out of bounds [0, 1]"
                )
                continue

            if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
                report.invalid_bboxes += 1
                report.invalid_bbox_details.append(
                    f"{label_path.name}:L{line_num} Dimensions w={width}, h={height} out of bounds (0, 1]"
                )
                continue

            # Check if bbox overflows boundaries
            x_min = x_center - width / 2.0
            x_max = x_center + width / 2.0
            y_min = y_center - height / 2.0
            y_max = y_center + height / 2.0

            if x_min < -0.05 or x_max > 1.05 or y_min < -0.05 or y_max > 1.05:
                report.invalid_bboxes += 1
                report.invalid_bbox_details.append(
                    f"{label_path.name}:L{line_num} Bounding box extends far outside image frame"
                )
                continue

            report.instances_per_class[cls_id] += 1
            classes_in_this_image.add(cls_id)

        for c in classes_in_this_image:
            report.images_per_class[c] += 1

    # 3. Class Imbalance Assessment
    counts = [report.instances_per_class.get(cid, 0) for cid in valid_class_ids]
    max_c = max(counts) if counts else 0
    min_c = min(counts) if counts else 0

    for cid in valid_class_ids:
        c_inst = report.instances_per_class.get(cid, 0)
        c_name = class_names.get(cid, f"Class_{cid}")
        if c_inst < min_instances_threshold:
            report.imbalance_warnings.append(
                f"Class '{c_name}' (ID {cid}) has only {c_inst} instances (< {min_instances_threshold})."
            )

    if min_c > 0 and (max_c / min_c) > imbalance_ratio_threshold:
        report.imbalance_warnings.append(
            f"Severe class ratio disparity detected: Max={max_c} vs Min={min_c} (Ratio: {max_c/min_c:.1f}x > {imbalance_ratio_threshold}x)."
        )
    elif min_c == 0 and max_c > 0:
        report.imbalance_warnings.append(
            "One or more defined classes have ZERO instances in the dataset."
        )

    return report


def print_validation_report(report: ValidationReport, class_names: Dict[int, str]) -> None:
    print("\n" + "=" * 70)
    print("           DATASET INTEGRITY & VALIDATION REPORT")
    print("=" * 70)
    print(f"Total Images Scanned       : {report.total_images}")
    print(f"Annotated Images           : {report.annotated_images}")
    print(f"Empty-Label (Background)   : {report.empty_label_images}")
    print(f"Missing Label Files        : {report.missing_labels}")
    print(f"Corrupt Image Files        : {report.corrupt_images}")
    print(f"Invalid Bounding Boxes     : {report.invalid_bboxes}")
    print("-" * 70)
    print("CLASS BREAKDOWN:")
    print(f"{'Class ID':<10} {'Class Name':<28} {'Images':<12} {'Instances':<12}")
    print("-" * 70)

    total_instances = sum(report.instances_per_class.values())
    for cid in sorted(class_names.keys()):
        name = class_names[cid]
        imgs = report.images_per_class.get(cid, 0)
        inst = report.instances_per_class.get(cid, 0)
        pct = (inst / total_instances * 100.0) if total_instances > 0 else 0.0
        print(f"{cid:<10} {name:<28} {imgs:<12} {inst:<6} ({pct:>5.1f}%)")

    print("-" * 70)
    print(f"Total Object Instances     : {total_instances}")

    if report.imbalance_warnings:
        print("-" * 70)
        print("⚠️  CLASS IMBALANCE & DATASET WARNINGS:")
        for w in report.imbalance_warnings:
            print(f"   - {w}")

    if report.corrupt_files:
        print("-" * 70)
        print("❌ CORRUPT FILES:")
        for f in report.corrupt_files[:10]:
            print(f"   - {f}")

    if report.invalid_bbox_details:
        print("-" * 70)
        print("❌ INVALID BOUNDING BOXES (First 10):")
        for detail in report.invalid_bbox_details[:10]:
            print(f"   - {detail}")

    print("=" * 70 + "\n")


def split_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    dataset_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Splits validated dataset into 70/20/10 reproducible train/val/test partitions.
    Maintains class stratification while guaranteeing valid non-empty partitions.
    """
    random.seed(seed)

    image_files = sorted([
        f for f in raw_images_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not image_files:
        raise ValueError(f"No images found to split in {raw_images_dir}")

    total_images = len(image_files)

    # Map images to their primary class
    image_to_class: Dict[Path, int] = {}
    for img_path in image_files:
        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        primary_cls = -1
        if lbl_path.exists():
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                    if lines:
                        primary_cls = int(lines[0].split()[0])
            except Exception:
                primary_cls = -1
        image_to_class[img_path] = primary_cls

    # Group by primary class
    class_groups: Dict[int, List[Path]] = defaultdict(list)
    for img_path, cls_id in image_to_class.items():
        class_groups[cls_id].append(img_path)

    # Sort keys for deterministic behavior across environments
    sorted_classes = sorted(class_groups.keys())
    for cid in sorted_classes:
        random.shuffle(class_groups[cid])

    # If dataset has enough images overall (>= 3), compute global target counts
    total_val = max(1, int(round(total_images * val_ratio))) if total_images >= 5 else (1 if total_images >= 3 else 0)
    total_test = max(1, int(round(total_images * test_ratio))) if total_images >= 10 else (1 if total_images >= 4 else 0)
    total_train = total_images - total_val - total_test

    if total_train <= 0:
        total_train = max(1, total_images - 2)
        total_val = 1 if total_images >= 2 else 0
        total_test = 1 if total_images >= 3 else 0

    train_set: List[Path] = []
    val_set: List[Path] = []
    test_set: List[Path] = []

    # Stratified round-robin allocation across classes
    all_ordered: List[Path] = []
    # Interleave classes to maintain stratified distribution
    max_len = max(len(grp) for grp in class_groups.values()) if class_groups else 0
    for i in range(max_len):
        for cid in sorted_classes:
            if i < len(class_groups[cid]):
                all_ordered.append(class_groups[cid][i])

    train_set = all_ordered[:total_train]
    val_set = all_ordered[total_train:total_train + total_val]
    test_set = all_ordered[total_train + total_val:]

    # Final deterministic shuffle per split
    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    splits = {
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }

    # Clean existing destination directories
    for split_name in ["train", "val", "test"]:
        img_dest = dataset_root / split_name / "images"
        lbl_dest = dataset_root / split_name / "labels"
        if img_dest.exists():
            shutil.rmtree(img_dest)
        if lbl_dest.exists():
            shutil.rmtree(lbl_dest)
        img_dest.mkdir(parents=True, exist_ok=True)
        lbl_dest.mkdir(parents=True, exist_ok=True)

    counts = {}
    for split_name, img_list in splits.items():
        img_dest = dataset_root / split_name / "images"
        lbl_dest = dataset_root / split_name / "labels"

        for img_path in img_list:
            shutil.copy2(img_path, img_dest / img_path.name)
            lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, lbl_dest / f"{img_path.stem}.txt")
            else:
                (lbl_dest / f"{img_path.stem}.txt").touch()

        counts[split_name] = len(img_list)

    return counts


def generate_smoke_test_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    class_names: Dict[int, str],
    num_samples: int = 16,
) -> None:
    """
    GENERATES A MINIMAL SYNTHETIC DATASET STRICTLY FOR PIPELINE SMOKE-TESTING.
    
    WARNING:
    This data is ONLY for verifying that code, paths, training scripts,
    and inference endpoints execute without crashing.
    It MUST NEVER be used for model evaluation or presented as real waste data.
    """
    logger.warning("=" * 60)
    logger.warning("GENERATING SYNTHETIC SMOKE TEST DATASET")
    logger.warning("PURPOSE: Code execution & pipeline verification ONLY.")
    logger.warning("DO NOT USE FOR ACTUAL MODEL TRAINING OR ACCURACY BENCHMARKS.")
    logger.warning("=" * 60)

    raw_images_dir.mkdir(parents=True, exist_ok=True)
    raw_labels_dir.mkdir(parents=True, exist_ok=True)

    # Clean any previous smoke data
    for f in raw_images_dir.glob("smoke_test_*.jpg"):
        f.unlink()
    for f in raw_labels_dir.glob("smoke_test_*.txt"):
        f.unlink()

    colors = [
        (255, 75, 75),   # PET
        (75, 255, 75),   # HDPE
        (75, 75, 255),   # PVC
        (255, 255, 75),  # LDPE
        (255, 75, 255),  # PP
        (75, 255, 255),  # PS
    ]

    for i in range(num_samples):
        img_w, img_h = 640, 640
        # Background variation
        bg_color = (
            230 + (i * 3) % 25,
            230 + (i * 5) % 25,
            230 + (i * 7) % 25,
        )
        img = Image.new("RGB", (img_w, img_h), color=bg_color)
        draw = ImageDraw.Draw(img)

        # Place 1-3 objects per image
        num_objects = (i % 3) + 1
        labels: List[str] = []

        for obj_idx in range(num_objects):
            cls_id = (i + obj_idx) % len(class_names)
            color = colors[cls_id % len(colors)]

            box_w = random.randint(80, 200)
            box_h = random.randint(80, 220)
            x1 = random.randint(20, img_w - box_w - 20)
            y1 = random.randint(20, img_h - box_h - 20)
            x2 = x1 + box_w
            y2 = y1 + box_h

            # Draw synthetic object
            draw.rectangle([x1, y1, x2, y2], fill=color, outline=(20, 20, 20), width=3)

            # YOLO format
            x_center = ((x1 + x2) / 2.0) / img_w
            y_center = ((y1 + y2) / 2.0) / img_h
            norm_w = box_w / img_w
            norm_h = box_h / img_h

            labels.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

        img_name = f"smoke_test_{i:04d}.jpg"
        lbl_name = f"smoke_test_{i:04d}.txt"

        img.save(raw_images_dir / img_name, quality=95)
        with open(raw_labels_dir / lbl_name, "w", encoding="utf-8") as f:
            f.write("\n".join(labels) + "\n")

    logger.info("Generated %d synthetic smoke-test images in %s", num_samples, raw_images_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dataset Preparation, Validation, and Split Tool for AI Recycling."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to data.yaml (default: resolved relative to project root).",
    )
    parser.add_argument(
        "--raw-images",
        type=str,
        default=None,
        help="Path to raw un-split images directory.",
    )
    parser.add_argument(
        "--raw-labels",
        type=str,
        default=None,
        help="Path to raw un-split labels directory.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Training partition ratio (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Validation partition ratio (default: 0.20).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.10,
        help="Test partition ratio (default: 0.10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split (default: 42).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Perform validation reporting only without modifying dataset splits.",
    )
    parser.add_argument(
        "--generate-smoke-sample",
        type=int,
        nargs="?",
        const=16,
        default=0,
        help="Generate synthetic smoke-test dataset (pipeline smoke testing ONLY).",
    )

    args = parser.parse_args()

    # Dynamic path resolution relative to this script location
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    dataset_root = project_root / "ml" / "dataset"

    config_path = Path(args.config) if args.config else (dataset_root / "data.yaml")
    config = load_yaml_config(config_path)

    # Class mappings: ensure keys are ints
    class_names: Dict[int, str] = {
        int(k): str(v) for k, v in config.get("names", {}).items()
    }

    raw_images_dir = (
        Path(args.raw_images) if args.raw_images else (dataset_root / "raw" / "images")
    )
    raw_labels_dir = (
        Path(args.raw_labels) if args.raw_labels else (dataset_root / "raw" / "labels")
    )

    if args.generate_smoke_sample > 0:
        generate_smoke_test_dataset(
            raw_images_dir,
            raw_labels_dir,
            class_names,
            num_samples=args.generate_smoke_sample,
        )

    # 1. Validation Report
    report = validate_dataset(raw_images_dir, raw_labels_dir, class_names)
    print_validation_report(report, class_names)

    if not report.is_valid:
        logger.error("Dataset validation failed. Please fix corrupt/invalid files before splitting.")
        if not args.check_only:
            sys.exit(1)

    if args.check_only:
        logger.info("Check-only flag enabled. Skipping dataset partition.")
        return

    # 2. Partition Dataset
    logger.info(
        "Splitting dataset with seed=%d (Train: %.0f%%, Val: %.0f%%, Test: %.0f%%)...",
        args.seed,
        args.train_ratio * 100,
        args.val_ratio * 100,
        args.test_ratio * 100,
    )

    counts = split_dataset(
        raw_images_dir,
        raw_labels_dir,
        dataset_root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print("=" * 70)
    print("                    DATASET SPLIT COMPLETE")
    print("=" * 70)
    print(f"Training Partition   : {counts.get('train', 0)} images (ml/dataset/train/)")
    print(f"Validation Partition : {counts.get('val', 0)} images (ml/dataset/val/)")
    print(f"Test Partition       : {counts.get('test', 0)} images (ml/dataset/test/)")
    print("=" * 70)


if __name__ == "__main__":
    main()
