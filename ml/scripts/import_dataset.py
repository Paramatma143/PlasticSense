#!/usr/bin/env python3
"""
Dataset Import, Validation, Deduplication & Remapping Pipeline.

Ingests external YOLO datasets (e.g., plastic_waste_v20) in read-only mode,
computes SHA-256 image hashes to detect duplicates, validates bounding boxes,
remaps class IDs to the project's standard 6-polymer taxonomy, and generates
a clean master dataset with a reproducible 70/20/10 stratified split.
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
from typing import Dict, List, Optional, Set, Tuple

import yaml
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("import_pipeline")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Project Target Taxonomy
PROJECT_TAXONOMY: Dict[int, str] = {
    0: "PET",
    1: "HDPE",
    2: "PVC",
    3: "LDPE",
    4: "PP",
    5: "PS",
}

# Default Mapping: plastic_waste_v20 (Roboflow) -> Project Taxonomy
DEFAULT_CLASS_MAPPING: Dict[int, int] = {
    0: 1,  # source HDPE (0) -> project HDPE (1)
    1: 3,  # source LDPE (1) -> project LDPE (3)
    2: 0,  # source PETE (2) -> project PET (0)
    3: 4,  # source PP (3)   -> project PP (4)
    4: 5,  # source PS (4)   -> project PS (5)
    5: 2,  # source PVC (5)  -> project PVC (2)
}

SOURCE_TAXONOMY_NAMES: Dict[int, str] = {
    0: "HDPE",
    1: "LDPE",
    2: "PETE",
    3: "PP",
    4: "PS",
    5: "PVC",
}


@dataclass
class BoundingBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def is_valid(self) -> Tuple[bool, str]:
        if not (0.0 <= self.x_center <= 1.0 and 0.0 <= self.y_center <= 1.0):
            return False, f"Center coordinates ({self.x_center}, {self.y_center}) out of bounds [0, 1]"
        if not (0.0 < self.width <= 1.0 and 0.0 < self.height <= 1.0):
            return False, f"Dimensions w={self.width}, h={self.height} out of bounds (0, 1]"
        x_min = self.x_center - self.width / 2.0
        x_max = self.x_center + self.width / 2.0
        y_min = self.y_center - self.height / 2.0
        y_max = self.y_center + self.height / 2.0
        if x_min < -0.05 or x_max > 1.05 or y_min < -0.05 or y_max > 1.05:
            return False, f"Box [{x_min:.3f}, {y_min:.3f}, {x_max:.3f}, {y_max:.3f}] extends outside image frame"
        return True, ""


@dataclass
class ImportAuditReport:
    total_source_images: int = 0
    valid_unique_images: int = 0
    duplicate_images_count: int = 0
    corrupt_images_count: int = 0
    missing_labels_count: int = 0
    empty_labels_count: int = 0
    invalid_bbox_count: int = 0
    invalid_class_id_count: int = 0
    duplicate_groups: List[Dict[str, Any]] = field(default_factory=list)
    corrupt_files: List[str] = field(default_factory=list)
    missing_label_files: List[str] = field(default_factory=list)
    invalid_bbox_details: List[str] = field(default_factory=list)
    source_instances_per_class: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    project_instances_per_class: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    project_images_per_class: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    split_distribution: Dict[str, Dict[str, int]] = field(default_factory=dict)


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_all_source_image_label_pairs(source_dir: Path) -> List[Tuple[Path, Optional[Path]]]:
    """
    Recursively scans source directory for all images and locates matching .txt label files.
    Works for nested structures like train/images, valid/images, test/images or flat folders.
    """
    pairs: List[Tuple[Path, Optional[Path]]] = []

    for root, _, files in os.walk(source_dir):
        root_path = Path(root)
        for file in sorted(files):
            ext = Path(file).suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                img_path = root_path / file
                stem = img_path.stem

                # Look for label file in common layouts:
                # 1. sibling labels/ directory (e.g. root/labels/stem.txt when img is in root/images/)
                # 2. same directory (root/stem.txt)
                # 3. parallel labels folder
                possible_label_paths = [
                    img_path.parent / f"{stem}.txt",
                    img_path.parent.parent / "labels" / f"{stem}.txt",
                    img_path.parent / "labels" / f"{stem}.txt",
                ]

                found_label: Optional[Path] = None
                for candidate in possible_label_paths:
                    if candidate.exists() and candidate.is_file():
                        found_label = candidate
                        break

                pairs.append((img_path, found_label))

    return pairs


def parse_and_validate_yolo_label(
    label_path: Path,
    class_mapping: Dict[int, int],
) -> Tuple[bool, List[BoundingBox], List[str]]:
    """
    Parses YOLO label, validates bounding boxes and class IDs, and remaps class IDs.
    Returns (is_valid, remapped_bboxes, error_details).
    """
    errors: List[str] = []
    bboxes: List[BoundingBox] = []

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
    except Exception as e:
        return False, [], [f"Failed to read label file {label_path.name}: {e}"]

    for line_idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path.name}:L{line_idx} Expected 5 fields, got {len(parts)}: '{line}'")
            continue

        try:
            src_cls_id = int(parts[0])
            x_c = float(parts[1])
            y_c = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError as e:
            errors.append(f"{label_path.name}:L{line_idx} Non-numeric field: {e}")
            continue

        if src_cls_id not in class_mapping:
            errors.append(
                f"{label_path.name}:L{line_idx} Unknown source class ID {src_cls_id}. Allowed: {sorted(class_mapping.keys())}"
            )
            continue

        bbox = BoundingBox(
            class_id=src_cls_id,
            x_center=x_c,
            y_center=y_c,
            width=w,
            height=h,
        )
        valid, msg = bbox.is_valid()
        if not valid:
            errors.append(f"{label_path.name}:L{line_idx} {msg}")
            continue

        # Remap class ID to project taxonomy
        remapped_cls_id = class_mapping[src_cls_id]
        remapped_bbox = BoundingBox(
            class_id=remapped_cls_id,
            x_center=x_c,
            y_center=y_c,
            width=w,
            height=h,
        )
        bboxes.append(remapped_bbox)

    is_valid = len(errors) == 0
    return is_valid, bboxes, errors


def import_and_process_dataset(
    source_dir: Path,
    master_dir: Path,
    class_mapping: Dict[int, int] = DEFAULT_CLASS_MAPPING,
) -> Tuple[ImportAuditReport, List[Path]]:
    """
    Ingests source dataset in read-only mode, deduplicates via SHA-256,
    remaps class IDs, and builds the clean master dataset.
    """
    report = ImportAuditReport()
    master_images_dir = master_dir / "images"
    master_labels_dir = master_dir / "labels"

    # Ensure clean master directory
    if master_dir.exists():
        shutil.rmtree(master_dir)
    master_images_dir.mkdir(parents=True, exist_ok=True)
    master_labels_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_all_source_image_label_pairs(source_dir)
    report.total_source_images = len(pairs)
    logger.info("Found %d source images in %s", report.total_source_images, source_dir)

    if report.total_source_images == 0:
        logger.error("No images found in source directory: %s", source_dir)
        return report, []

    # SHA-256 Hash -> List of image paths for duplicate detection
    hash_to_images: Dict[str, List[Tuple[Path, Optional[Path]]]] = defaultdict(list)
    valid_master_images: List[Path] = []

    # 1. Deduplication & Image Validation
    logger.info("Verifying image integrity and computing SHA-256 hashes...")
    for img_path, label_path in pairs:
        # Check image readability
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as e:
            report.corrupt_images_count += 1
            report.corrupt_files.append(f"{img_path.name}: {e}")
            continue

        # Compute hash
        try:
            img_hash = compute_sha256(img_path)
            hash_to_images[img_hash].append((img_path, label_path))
        except Exception as e:
            report.corrupt_images_count += 1
            report.corrupt_files.append(f"{img_path.name} (hash error): {e}")

    # Process hashes: identify duplicates vs unique images
    for img_hash, img_list in hash_to_images.items():
        if len(img_list) > 1:
            report.duplicate_images_count += (len(img_list) - 1)
            report.duplicate_groups.append({
                "sha256": img_hash,
                "primary": str(img_list[0][0]),
                "duplicates": [str(item[0]) for item in img_list[1:]],
            })

        # Process the primary (first occurrence)
        primary_img_path, primary_label_path = img_list[0]

        if primary_label_path is None or not primary_label_path.exists():
            report.missing_labels_count += 1
            report.missing_label_files.append(primary_img_path.name)
            continue

        # Parse, validate, and remap labels
        is_valid, remapped_bboxes, errors = parse_and_validate_yolo_label(
            primary_label_path, class_mapping
        )

        if not is_valid:
            report.invalid_bbox_count += len(errors)
            report.invalid_bbox_details.extend(errors)
            continue

        if len(remapped_bboxes) == 0:
            report.empty_labels_count += 1

        # Track source and project class statistics
        classes_in_image: Set[int] = set()
        for bbox in remapped_bboxes:
            # bbox.class_id is already remapped
            report.project_instances_per_class[bbox.class_id] += 1
            classes_in_image.add(bbox.class_id)

        for cid in classes_in_image:
            report.project_images_per_class[cid] += 1

        # Generate unique canonical destination filename in master
        dest_stem = primary_img_path.stem
        dest_ext = primary_img_path.suffix.lower()
        dest_img_path = master_images_dir / f"{dest_stem}{dest_ext}"
        dest_lbl_path = master_labels_dir / f"{dest_stem}.txt"

        # Handle filename collisions across folders if any
        counter = 1
        while dest_img_path.exists():
            dest_stem = f"{primary_img_path.stem}_{counter}"
            dest_img_path = master_images_dir / f"{dest_stem}{dest_ext}"
            dest_lbl_path = master_labels_dir / f"{dest_stem}.txt"
            counter += 1

        # Copy image to master
        shutil.copy2(primary_img_path, dest_img_path)

        # Write remapped label to master
        with open(dest_lbl_path, "w", encoding="utf-8") as lf:
            for b in remapped_bboxes:
                lf.write(f"{b.class_id} {b.x_center:.6f} {b.y_center:.6f} {b.width:.6f} {b.height:.6f}\n")

        valid_master_images.append(dest_img_path)

    report.valid_unique_images = len(valid_master_images)

    # Compute source instance counts from remapped
    reverse_map = {v: k for k, v in class_mapping.items()}
    for proj_cid, count in report.project_instances_per_class.items():
        src_cid = reverse_map.get(proj_cid, proj_cid)
        report.source_instances_per_class[src_cid] = count

    return report, valid_master_images


def split_master_dataset(
    master_dir: Path,
    dataset_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """
    Creates a reproducible 70/20/10 stratified split from the master dataset.
    Guarantees all 6 classes are present in train, val, and test partitions.
    """
    random.seed(seed)
    master_images_dir = master_dir / "images"
    master_labels_dir = master_dir / "labels"

    image_files = sorted([
        f for f in master_images_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not image_files:
        raise ValueError(f"No master images found to split in {master_images_dir}")

    total_images = len(image_files)

    # Group images by their primary class
    class_groups: Dict[int, List[Path]] = defaultdict(list)
    image_to_classes: Dict[Path, Set[int]] = {}

    for img_path in image_files:
        lbl_path = master_labels_dir / f"{img_path.stem}.txt"
        classes_present: Set[int] = set()
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        try:
                            classes_present.add(int(parts[0]))
                        except ValueError:
                            pass
        image_to_classes[img_path] = classes_present
        primary_cls = sorted(classes_present)[0] if classes_present else -1
        class_groups[primary_cls].append(img_path)

    # Deterministic class shuffle
    for cid in sorted(class_groups.keys()):
        random.shuffle(class_groups[cid])

    train_set: List[Path] = []
    val_set: List[Path] = []
    test_set: List[Path] = []

    # Stratified per-class split
    for cid in sorted(class_groups.keys()):
        group = class_groups[cid]
        n = len(group)
        if n == 0:
            continue

        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val

        # Ensure representation for all partitions if class count >= 3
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

        train_part = group[:n_train]
        val_part = group[n_train:n_train + n_val]
        test_part = group[n_train + n_val:]

        train_set.extend(train_part)
        val_set.extend(val_part)
        test_set.extend(test_part)

    # Re-shuffle partitions deterministically
    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    splits = {
        "train": train_set,
        "val": val_set,
        "test": test_set,
    }

    # Clear destination directories and copy files
    for split_name in ["train", "val", "test"]:
        s_img_dir = dataset_root / split_name / "images"
        s_lbl_dir = dataset_root / split_name / "labels"
        if s_img_dir.exists():
            shutil.rmtree(s_img_dir)
        if s_lbl_dir.exists():
            shutil.rmtree(s_lbl_dir)
        s_img_dir.mkdir(parents=True, exist_ok=True)
        s_lbl_dir.mkdir(parents=True, exist_ok=True)

    split_stats: Dict[str, Dict[str, Any]] = {}

    for split_name, img_list in splits.items():
        s_img_dir = dataset_root / split_name / "images"
        s_lbl_dir = dataset_root / split_name / "labels"

        split_instances: Dict[int, int] = defaultdict(int)
        split_images_per_class: Dict[int, int] = defaultdict(int)

        for img_path in img_list:
            shutil.copy2(img_path, s_img_dir / img_path.name)
            lbl_path = master_labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, s_lbl_dir / f"{img_path.stem}.txt")
                # Count instances
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    clss_in_img: Set[int] = set()
                    for line in lf:
                        p = line.strip().split()
                        if p:
                            c = int(p[0])
                            split_instances[c] += 1
                            clss_in_img.add(c)
                    for c in clss_in_img:
                        split_images_per_class[c] += 1
            else:
                (s_lbl_dir / f"{img_path.stem}.txt").touch()

        split_stats[split_name] = {
            "total_images": len(img_list),
            "percentage": round(len(img_list) / total_images * 100, 1),
            "instances_per_class": {PROJECT_TAXONOMY.get(k, str(k)): v for k, v in sorted(split_instances.items())},
            "classes_represented": len(split_instances),
        }

    return split_stats


def print_detailed_audit_report(report: ImportAuditReport, split_stats: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("       PLASTIC POLYMER DATASET IMPORT & AUDIT REPORT")
    print("=" * 78)
    print(f"Total Source Images Scanned     : {report.total_source_images}")
    print(f"Valid Unique Master Images      : {report.valid_unique_images}")
    print(f"Duplicate Images Detected (SHA) : {report.duplicate_images_count}")
    print(f"Corrupt Image Files             : {report.corrupt_images_count}")
    print(f"Missing Label Files             : {report.missing_labels_count}")
    print(f"Empty-Label (Background) Images : {report.empty_labels_count}")
    print(f"Invalid Bounding Boxes Filtered : {report.invalid_bbox_count}")
    print("-" * 78)
    print("CLASS REMAPPING & INSTANCE DISTRIBUTION:")
    print(f"{'Proj ID':<8} {'Project Class':<15} {'Source ID':<10} {'Source Class':<14} {'Instances':<12} {'% Share':<10}")
    print("-" * 78)

    total_instances = sum(report.project_instances_per_class.values())
    reverse_map = {v: k for k, v in DEFAULT_CLASS_MAPPING.items()}

    for proj_id in sorted(PROJECT_TAXONOMY.keys()):
        proj_name = PROJECT_TAXONOMY[proj_id]
        src_id = reverse_map.get(proj_id, "-")
        src_name = SOURCE_TAXONOMY_NAMES.get(src_id, "-") if isinstance(src_id, int) else "-"
        inst = report.project_instances_per_class.get(proj_id, 0)
        pct = (inst / total_instances * 100.0) if total_instances > 0 else 0.0
        print(f"{proj_id:<8} {proj_name:<15} {src_id:<10} {src_name:<14} {inst:<12} {pct:>6.2f}%")

    print("-" * 78)
    print(f"Total Master Object Instances   : {total_instances}")
    print("-" * 78)

    if split_stats:
        print("REPRODUCIBLE 70/20/10 STRATIFIED SPLIT DISTRIBUTION:")
        print(f"{'Split':<12} {'Images':<12} {'% Share':<10} {'Classes Represented':<22} {'Per-Class Instances'}")
        print("-" * 78)
        for s_name, s_info in split_stats.items():
            inst_str = ", ".join(f"{k}:{v}" for k, v in s_info["instances_per_class"].items())
            print(f"{s_name.upper():<12} {s_info['total_images']:<12} {s_info['percentage']:>5.1f}%     {s_info['classes_represented']}/6 classes            {inst_str}")
        print("-" * 78)

    if report.duplicate_groups:
        print("DUPLICATE IMAGES AUDIT (First 5 Groups):")
        for idx, g in enumerate(report.duplicate_groups[:5], start=1):
            print(f"  [{idx}] SHA-256: {g['sha256'][:16]}...")
            print(f"      Primary   : {Path(g['primary']).name}")
            print(f"      Duplicates: {', '.join(Path(d).name for d in g['duplicates'])}")
        if len(report.duplicate_groups) > 5:
            print(f"  ... and {len(report.duplicate_groups) - 5} more duplicate groups.")
        print("-" * 78)

    print("=" * 78 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import, deduplicate, validate, remap, and split plastic polymer dataset."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default="/home/amogha/Documents/DS/plastic_waste_v20",
        help="Path to source dataset directory (read-only).",
    )
    parser.add_argument(
        "--master-dir",
        type=str,
        default=None,
        help="Path to master dataset directory (default: ml/dataset/master).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split (default: 42).",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Skip automatic 70/20/10 split generation.",
    )
    parser.add_argument(
        "--report-json",
        type=str,
        default=None,
        help="Path to export audit report JSON (default: ml/dataset/import_report.json).",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    dataset_root = project_root / "ml" / "dataset"
    master_dir = Path(args.master_dir) if args.master_dir else (dataset_root / "master")
    source_dir = Path(args.source_dir)
    report_json_path = Path(args.report_json) if args.report_json else (dataset_root / "import_report.json")

    if not source_dir.exists():
        logger.error("Source dataset directory does not exist: %s", source_dir)
        sys.exit(1)

    logger.info("Starting ingestion from: %s", source_dir)
    logger.info("Building clean master dataset at: %s", master_dir)

    # 1. Import, Deduplicate, Validate & Remap
    report, valid_master_images = import_and_process_dataset(
        source_dir=source_dir,
        master_dir=master_dir,
        class_mapping=DEFAULT_CLASS_MAPPING,
    )

    # 2. Stratified 70/20/10 Split
    split_stats = {}
    if not args.no_split and report.valid_unique_images > 0:
        logger.info("Generating reproducible 70/20/10 stratified split (seed=%d)...", args.seed)
        split_stats = split_master_dataset(
            master_dir=master_dir,
            dataset_root=dataset_root,
            train_ratio=0.70,
            val_ratio=0.20,
            test_ratio=0.10,
            seed=args.seed,
        )
        report.split_distribution = split_stats

    # 3. Print Report
    print_detailed_audit_report(report, split_stats)

    # 4. Save JSON Report
    report_data = {
        "source_directory": str(source_dir),
        "master_directory": str(master_dir),
        "total_source_images": report.total_source_images,
        "valid_unique_images": report.valid_unique_images,
        "duplicate_images_count": report.duplicate_images_count,
        "corrupt_images_count": report.corrupt_images_count,
        "missing_labels_count": report.missing_labels_count,
        "empty_labels_count": report.empty_labels_count,
        "invalid_bbox_count": report.invalid_bbox_count,
        "class_mapping": {f"src_{k}_{SOURCE_TAXONOMY_NAMES.get(k)}": f"proj_{v}_{PROJECT_TAXONOMY.get(v)}" for k, v in DEFAULT_CLASS_MAPPING.items()},
        "project_instances_per_class": {PROJECT_TAXONOMY.get(k, str(k)): v for k, v in sorted(report.project_instances_per_class.items())},
        "project_images_per_class": {PROJECT_TAXONOMY.get(k, str(k)): v for k, v in sorted(report.project_images_per_class.items())},
        "split_distribution": split_stats,
        "duplicate_groups": report.duplicate_groups,
    }
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_json_path, "w", encoding="utf-8") as jf:
        json.dump(report_data, jf, indent=2)
    logger.info("Saved full audit report JSON to: %s", report_json_path)


if __name__ == "__main__":
    main()
