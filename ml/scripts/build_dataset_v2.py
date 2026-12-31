#!/usr/bin/env python3
"""Build the isolated, audited PlasticSense Dataset V2 (no training involved)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

CLASS_NAMES = {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}
V19_REMAP = {0: 1, 1: 3, 2: 0, 3: 4, 4: 5, 5: 2}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPSILON = 1e-6
# Flags only: difficult but valid samples remain in V2.
QUALITY_THRESHOLDS = {
    "tiny_box_area": 0.001, "extremely_tiny_box_area": 0.0001,
    "extreme_aspect_ratio": 10.0, "high_object_density": 8,
    "overlap_iou": 0.5,
}


@dataclass
class Sample:
    source: str
    source_split: str
    image: Path
    label: Path
    name: str
    sha256: str
    boxes: list[tuple[int, float, float, float, float]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(path: Path, remap: dict[int, int] | None = None) -> tuple[list[tuple[int, float, float, float, float]] | None, str | None]:
    """Return remapped YOLO boxes, or a precise invalid reason. Empty labels are valid."""
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        return None, f"unreadable_label: {exc}"
    boxes = []
    for number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        fields = raw.split()
        if len(fields) != 5:
            return None, f"malformed_label_line_{number}: expected 5 fields, got {len(fields)}"
        try:
            source_class = int(fields[0])
            values = [float(value) for value in fields[1:]]
        except ValueError:
            return None, f"malformed_label_line_{number}: non-numeric class or coordinate"
        cls = remap.get(source_class) if remap is not None else source_class
        if cls not in CLASS_NAMES:
            return None, f"invalid_class_line_{number}: {source_class}"
        xc, yc, width, height = values
        if not all(math.isfinite(value) for value in values):
            return None, f"invalid_coordinate_line_{number}: non-finite value"
        if not (-EPSILON <= xc <= 1 + EPSILON and -EPSILON <= yc <= 1 + EPSILON and
                EPSILON < width <= 1 + EPSILON and EPSILON < height <= 1 + EPSILON):
            return None, f"invalid_coordinate_line_{number}: outside normalized bounds"
        # Values a tiny rounding amount beyond a border are normalised safely.
        boxes.append((cls, min(1., max(0., xc)), min(1., max(0., yc)), min(1., width), min(1., height)))
    return boxes, None


def readable_image(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            image.verify()
        return None
    except Exception as exc:
        return f"corrupted_image: {exc}"


def iter_source(existing_dir: Path, roboflow_dir: Path) -> Iterable[tuple[str, str, Path, Path, dict[int, int] | None]]:
    for image in sorted((existing_dir / "images").iterdir()):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
            yield "existing", "candidate", image, existing_dir / "labels" / f"{image.stem}.txt", None
    for split in ("train", "valid", "test"):
        image_dir, label_dir = roboflow_dir / split / "images", roboflow_dir / split / "labels"
        for image in sorted(image_dir.iterdir()):
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                yield "v19", split, image, label_dir / f"{image.stem}.txt", V19_REMAP


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    intersect = max(0., min(ax2, bx2) - max(ax1, bx1)) * max(0., min(ay2, by2) - max(ay1, by1))
    union = a[3] * a[4] + b[3] * b[4] - intersect
    return intersect / union if union else 0.


def quality_flags(boxes) -> Counter:
    flags = Counter()
    for box in boxes:
        area, ratio = box[3] * box[4], max(box[3] / box[4], box[4] / box[3])
        if area < QUALITY_THRESHOLDS["tiny_box_area"]: flags["tiny_boxes"] += 1
        if area < QUALITY_THRESHOLDS["extremely_tiny_box_area"]: flags["extremely_tiny_boxes"] += 1
        if ratio > QUALITY_THRESHOLDS["extreme_aspect_ratio"]: flags["extreme_aspect_boxes"] += 1
    if len(boxes) >= QUALITY_THRESHOLDS["high_object_density"]: flags["high_density_images"] += 1
    for index, box in enumerate(boxes):
        if any(_iou(box, other) >= QUALITY_THRESHOLDS["overlap_iou"] for other in boxes[index + 1:]):
            flags["overlapping_box_pairs"] += 1
    return flags


def deterministic_split(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    """A deterministic multilabel-aware greedy assignment with exact 70/20/10 capacities."""
    count = len(samples)
    capacities = {"train": round(count * .7), "val": round(count * .2)}
    capacities["test"] = count - capacities["train"] - capacities["val"]
    totals = Counter(cls for sample in samples for cls in {box[0] for box in sample.boxes})
    targets = {split: {cls: totals[cls] * capacities[split] / count for cls in CLASS_NAMES} for split in capacities}
    rng = random.Random(seed)
    keyed = [(rng.random(), sample) for sample in samples]
    keyed.sort(key=lambda item: (-len({box[0] for box in item[1].boxes}), item[0], item[1].name))
    out, present = {split: [] for split in capacities}, {split: Counter() for split in capacities}
    for _, sample in keyed:
        classes = {box[0] for box in sample.boxes}
        choices = [split for split in capacities if len(out[split]) < capacities[split]]
        def score(split):
            class_need = sum(max(0., targets[split][cls] - present[split][cls]) / max(1., totals[cls]) for cls in classes)
            capacity_need = (capacities[split] - len(out[split])) / capacities[split]
            return class_need + 0.05 * capacity_need
        chosen = max(choices, key=lambda split: (score(split), capacities[split] - len(out[split]), split))
        out[chosen].append(sample)
        present[chosen].update(classes)
    return out


def distribution(splits: dict[str, list[Sample]]) -> dict:
    all_samples = [sample for values in splits.values() for sample in values]
    boxes = Counter(box[0] for sample in all_samples for box in sample.boxes)
    image_counts = Counter(cls for sample in all_samples for cls in {box[0] for box in sample.boxes})
    total = sum(boxes.values())
    classes = {CLASS_NAMES[cls]: {"images": image_counts[cls], "boxes": boxes[cls], "percentage": round(100 * boxes[cls] / total, 4) if total else 0} for cls in CLASS_NAMES}
    by_split = {}
    for split, values in splits.items():
        by_split[split] = {"images": len(values), "classes": {CLASS_NAMES[cls]: {"images": sum(cls in {b[0] for b in s.boxes} for s in values), "boxes": sum(b[0] == cls for s in values for b in s.boxes)} for cls in CLASS_NAMES}}
    return {"classes": classes, "splits": by_split, "total_boxes": total}


def audit_dir_for(output_dir: Path) -> Path:
    return output_dir.parent / "audit_v2"


def build(existing_dir: Path, roboflow_dir: Path, output_dir: Path, seed: int = 42, dry_run: bool = False) -> dict:
    rejected, duplicates, accepted, flags = [], [], [], Counter()
    source_counts = Counter()
    seen = {}
    # Orphans are explicitly audited even though they cannot become samples.
    for source, labels_dir, images_dir in [("existing", existing_dir / "labels", existing_dir / "images")] + [("v19:" + s, roboflow_dir / s / "labels", roboflow_dir / s / "images") for s in ("train", "valid", "test")]:
        for label in sorted(labels_dir.glob("*.txt")):
            if not any((images_dir / (label.stem + ext)).exists() for ext in IMAGE_EXTENSIONS):
                rejected.append({"source": source, "path": str(label), "reason": "orphan_label"})
    for source, original_split, image, label, remap in iter_source(existing_dir, roboflow_dir):
        source_counts[source] += 1
        issue = readable_image(image)
        if issue is None and not label.exists(): issue = "missing_label"
        boxes = None
        if issue is None: boxes, issue = parse_label(label, remap)
        if issue:
            rejected.append({"source": source, "source_split": original_split, "path": str(image), "reason": issue})
            continue
        digest = sha256_file(image)
        if digest in seen:
            duplicates.append({"sha256": digest, "retained": str(seen[digest].image), "duplicate": str(image), "source": source})
            continue
        # A digest makes names collision-proof and avoids source filenames exceeding NAME_MAX.
        stem = image.stem[:80]
        safe_name = f"{source}_{original_split}_{digest[:16]}_{stem}{image.suffix.lower()}"
        sample = Sample(source, original_split, image, label, safe_name, digest, boxes or [])
        seen[digest] = sample
        accepted.append(sample)
        flags.update(quality_flags(sample.boxes))
    splits = deterministic_split(accepted, seed)
    report = {"dataset": "PlasticSense Dataset V2", "seed": seed, "dry_run": dry_run,
              "source_data": {"existing_candidate_images": source_counts["existing"], "v19_images": source_counts["v19"], "initial_combined_pool": sum(source_counts.values())},
              "accepted_images": len(accepted), "rejected_records": len(rejected), "rejected_images": sum(item.get("path", "").lower().endswith(tuple(IMAGE_EXTENSIONS)) for item in rejected),
              "exact_duplicates": len(duplicates), "near_duplicates": 0, "quality_thresholds": QUALITY_THRESHOLDS,
              "quality_flags": dict(flags), "distribution": distribution(splits),
              "notes": ["Empty annotation files are retained as valid background images and counted in quality_flags.", "Near-perceptual duplicate detection was not enabled; exact SHA-256 duplicate detection was used."]}
    report["quality_flags"]["empty_labels"] = sum(not s.boxes for s in accepted)
    if not dry_run:
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
        audit_dir = audit_dir_for(output_dir)
        if audit_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing audit directory: {audit_dir}")
        for split, values in splits.items():
            for folder in (output_dir / split / "images", output_dir / split / "labels"):
                folder.mkdir(parents=True, exist_ok=True)
            for sample in values:
                target_image = output_dir / split / "images" / sample.name
                target_label = output_dir / split / "labels" / f"{Path(sample.name).stem}.txt"
                shutil.copy2(sample.image, target_image)
                target_label.write_text("".join(f"{cls} {xc:.8g} {yc:.8g} {w:.8g} {h:.8g}\n" for cls, xc, yc, w, h in sample.boxes), encoding="utf-8")
        (output_dir / "data.yaml").write_text(f"path: {output_dir}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnames:\n  0: PET\n  1: HDPE\n  2: PVC\n  3: LDPE\n  4: PP\n  5: PS\n", encoding="utf-8")
        audit_dir.mkdir(parents=True)
        (audit_dir / "dataset_v2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "duplicates.json").write_text(json.dumps(duplicates, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "rejected_files.json").write_text(json.dumps(rejected, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "dataset_v2_report.txt").write_text(render_report(report), encoding="utf-8")
    return report


def render_report(report: dict) -> str:
    lines = ["PlasticSense Dataset V2", "=" * 23, "", "SOURCE DATA"]
    source = report["source_data"]
    lines += [f"Existing approved images: {source['existing_candidate_images']}", f"Roboflow v19 images:     {source['v19_images']}", f"Initial combined pool:    {source['initial_combined_pool']}", f"Accepted: {report['accepted_images']}", f"Rejected image records: {report['rejected_images']}", f"Exact duplicates: {report['exact_duplicates']}", "", "QUALITY THRESHOLDS", json.dumps(report["quality_thresholds"], indent=2), "", "QUALITY FLAGS", json.dumps(report["quality_flags"], indent=2), "", "CLASS DISTRIBUTION"]
    for name, data in report["distribution"]["classes"].items(): lines.append(f"{name}: images={data['images']} boxes={data['boxes']} percentage={data['percentage']}%")
    lines += ["", "SPLITS"]
    for split, data in report["distribution"]["splits"].items(): lines.append(f"{split}: {data['images']} images")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--existing-dir", type=Path, required=True)
    parser.add_argument("--roboflow-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.existing_dir, args.roboflow_dir, args.output_dir, args.seed, args.dry_run)
    print(render_report(report), end="")
    print("DRY RUN: no files were created." if args.dry_run else f"Build complete: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
