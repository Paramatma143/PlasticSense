#!/usr/bin/env python3
"""Build an isolated, audited PlasticSense Dataset V3.

Design goals (see the V3 accuracy brief):

* Reuse approved V2 samples **read-only**; never modify ``ml/dataset_v2``.
* Support adding manually reviewed real-world images from a separate directory.
* Keep the six canonical class IDs and order.
* Validate YOLO label integrity and image/label correspondence.
* Detect exact duplicates and group near-duplicate / same-object images with a
  perceptual hash *before* splitting, so the same physical object cannot leak
  across train/val/test.
* Distribute empty/background images across all splits (V2 put them all in train).
* Emit an auditable manifest of source, duplicate decisions and split assignment.

This script refuses to overwrite existing output directories. It only writes
``ml/dataset_v3`` when ``--materialize`` is given; otherwise it performs a dry
run that produces the audit report and manifest only.

Uncertain objects must be resolved by a human reviewer before being placed in the
reviewed input directory; this builder never relabels boxes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

CLASS_NAMES = {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPSILON = 1e-6
# Hamming distance on a 64-bit dHash below/equal this is treated as a near-duplicate.
NEAR_DUP_HAMMING = 6
QUALITY_THRESHOLDS = {
    "tiny_box_area": 0.001,
    "extremely_tiny_box_area": 0.0001,
    "extreme_aspect_ratio": 10.0,
    "high_object_density": 8,
    "overlap_iou": 0.5,
}


@dataclass
class Sample:
    source: str
    source_split: str
    image: Path
    name: str
    sha256: str
    dhash: int
    boxes: List[Tuple[int, float, float, float, float]] = field(default_factory=list)

    @property
    def classes(self) -> set[int]:
        return {box[0] for box in self.boxes}

    @property
    def is_background(self) -> bool:
        return not self.boxes


# --------------------------------------------------------------------------- #
# Integrity helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(path: Path, hash_size: int = 8) -> Optional[int]:
    """Difference hash (64-bit). Robust to re-encoding/resizing near-duplicates."""
    try:
        with Image.open(path) as image:
            grey = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            arr = np.asarray(grey, dtype=np.int16)
    except Exception:
        return None
    bits = 0
    diff = arr[:, 1:] > arr[:, :-1]
    for value in diff.flatten():
        bits = (bits << 1) | int(value)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def parse_label(
    path: Path, remap: Optional[Dict[int, int]] = None
) -> Tuple[Optional[List[Tuple[int, float, float, float, float]]], Optional[str]]:
    """Return YOLO boxes, or a precise invalid reason. Empty labels are valid."""
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:  # pragma: no cover - unreadable file
        return None, f"unreadable_label: {exc}"
    boxes: List[Tuple[int, float, float, float, float]] = []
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
        if not (
            -EPSILON <= xc <= 1 + EPSILON
            and -EPSILON <= yc <= 1 + EPSILON
            and EPSILON < width <= 1 + EPSILON
            and EPSILON < height <= 1 + EPSILON
        ):
            return None, f"invalid_coordinate_line_{number}: outside normalized bounds"
        boxes.append(
            (cls, min(1.0, max(0.0, xc)), min(1.0, max(0.0, yc)), min(1.0, width), min(1.0, height))
        )
    return boxes, None


def readable_image(path: Path) -> Optional[str]:
    try:
        with Image.open(path) as image:
            image.verify()
        return None
    except Exception as exc:
        return f"corrupted_image: {exc}"


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    intersect = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a[3] * a[4] + b[3] * b[4] - intersect
    return intersect / union if union else 0.0


def quality_flags(boxes) -> Counter:
    flags: Counter = Counter()
    for box in boxes:
        area, ratio = box[3] * box[4], max(box[3] / box[4], box[4] / box[3])
        if area < QUALITY_THRESHOLDS["tiny_box_area"]:
            flags["tiny_boxes"] += 1
        if area < QUALITY_THRESHOLDS["extremely_tiny_box_area"]:
            flags["extremely_tiny_boxes"] += 1
        if ratio > QUALITY_THRESHOLDS["extreme_aspect_ratio"]:
            flags["extreme_aspect_boxes"] += 1
    if len(boxes) >= QUALITY_THRESHOLDS["high_object_density"]:
        flags["high_density_images"] += 1
    for index, box in enumerate(boxes):
        if any(_iou(box, other) >= QUALITY_THRESHOLDS["overlap_iou"] for other in boxes[index + 1:]):
            flags["overlapping_box_pairs"] += 1
    return flags


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def iter_v2_samples(dataset_v2: Path) -> Iterable[Tuple[str, str, Path, Path]]:
    for split in ("train", "val", "test"):
        images_dir = dataset_v2 / split / "images"
        labels_dir = dataset_v2 / split / "labels"
        for image in sorted(p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
            yield "v2", split, image, labels_dir / f"{image.stem}.txt"


def iter_reviewed_samples(reviewed_dir: Path) -> Iterable[Tuple[str, str, Path, Path]]:
    """Manually reviewed images: reviewed_dir/images/*.jpg + reviewed_dir/labels/*.txt."""
    images_dir = reviewed_dir / "images"
    labels_dir = reviewed_dir / "labels"
    if not images_dir.is_dir():
        return
    for image in sorted(p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        yield "reviewed", "reviewed", image, labels_dir / f"{image.stem}.txt"


def group_near_duplicates(samples: List[Sample]) -> List[List[Sample]]:
    """Union same-object images into groups using dHash Hamming distance.

    Uses a correct all-pairs numpy popcount with transitive union-find. An
    earlier top-16-bit bucketing variant silently missed neighbours whose hashes
    differed in the high bits and only compared against each group's first
    member, which could leak the same physical object across splits. The
    all-pairs union-find guarantees that any two images within
    ``NEAR_DUP_HAMMING`` (or connected through a chain) always share a group and
    therefore a split.
    """
    count = len(samples)
    if count == 0:
        return []
    hashes = np.fromiter((sample.dhash for sample in samples), dtype=np.uint64, count=count)
    parent = list(range(count))

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b

    block = 512
    for start in range(0, count, block):
        chunk = hashes[start:start + block]
        distance = np.bitwise_count(np.bitwise_xor(chunk[:, None], hashes[None, :]))
        rows, cols = np.nonzero(distance <= NEAR_DUP_HAMMING)
        for row, col in zip(rows.tolist(), cols.tolist()):
            index = start + row
            if col > index:
                union(index, col)

    grouped: Dict[int, List[Sample]] = defaultdict(list)
    for index, sample in enumerate(samples):
        grouped[find(index)].append(sample)
    return list(grouped.values())


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_groups(groups: List[List[Sample]], seed: int) -> Dict[str, List[Sample]]:
    """Assign whole near-duplicate groups to a single split (no leakage)."""
    count = sum(len(group) for group in groups)
    caps = {"train": round(count * 0.7), "val": round(count * 0.2)}
    caps["test"] = count - caps["train"] - caps["val"]

    totals = Counter(cls for group in groups for sample in group for cls in sample.classes)
    targets = {split: {cls: totals[cls] * caps[split] / count for cls in CLASS_NAMES} for split in caps}

    rng = random.Random(seed)
    # Backgrounds are separated so they can be spread across splits deliberately.
    backgrounds = [g for g in groups if all(s.is_background for s in g)]
    objects = [g for g in groups if not all(s.is_background for s in g)]
    objects.sort(key=lambda g: (-len({c for s in g for c in s.classes}), rng.random(), g[0].name))

    # Reserve proportional background capacity in every split so val/test also
    # receive empty-scene negatives (V2 left them all in train).
    total_bg = sum(len(g) for g in backgrounds)
    reserve = {split: min(caps[split], round(total_bg * caps[split] / count)) for split in caps}
    object_caps = {split: caps[split] - reserve[split] for split in caps}

    out: Dict[str, List[Sample]] = {split: [] for split in caps}
    present: Dict[str, Counter] = {split: Counter() for split in caps}

    def assign(group: List[Sample], capacity: Dict[str, int]) -> None:
        classes = {c for s in group for c in s.classes}
        choices = [split for split in caps if len(out[split]) + len(group) <= capacity[split]]
        if not choices:
            choices = list(caps)

        def score(split: str) -> float:
            class_need = sum(
                max(0.0, targets[split][cls] - present[split][cls]) / max(1.0, totals[cls]) for cls in classes
            )
            capacity_need = (caps[split] - len(out[split])) / caps[split]
            return class_need + 0.05 * capacity_need

        chosen = max(choices, key=lambda s: (score(s), capacity[s] - len(out[s]), s))
        out[chosen].extend(group)
        present[chosen].update(classes)

    for group in objects:
        assign(group, object_caps)
    backgrounds.sort(key=lambda g: (-len(g), g[0].name))
    for group in backgrounds:
        assign(group, caps)
    return out


def distribution(splits: Dict[str, List[Sample]]) -> Dict:
    all_samples = [s for values in splits.values() for s in values]
    boxes = Counter(box[0] for s in all_samples for box in s.boxes)
    image_counts = Counter(cls for s in all_samples for cls in s.classes)
    total = sum(boxes.values())
    classes = {
        CLASS_NAMES[cls]: {
            "images": image_counts[cls],
            "boxes": boxes[cls],
            "percentage": round(100 * boxes[cls] / total, 4) if total else 0,
        }
        for cls in CLASS_NAMES
    }
    by_split = {}
    for split, values in splits.items():
        by_split[split] = {
            "images": len(values),
            "background_images": sum(s.is_background for s in values),
            "classes": {
                CLASS_NAMES[cls]: {
                    "images": sum(cls in s.classes for s in values),
                    "boxes": sum(box[0] == cls for s in values for box in s.boxes),
                }
                for cls in CLASS_NAMES
            },
        }
    return {"classes": classes, "splits": by_split, "total_boxes": total}


def build(
    dataset_v2: Path,
    reviewed_dir: Optional[Path],
    output_dir: Path,
    seed: int = 42,
    materialize: bool = False,
) -> Dict:
    rejected: List[Dict] = []
    duplicates: List[Dict] = []
    manifest: List[Dict] = []
    flags: Counter = Counter()
    source_counts: Counter = Counter()

    seen_sha: Dict[str, str] = {}
    accepted: List[Sample] = []

    sources: List[Tuple[str, str, Path, Path]] = list(iter_v2_samples(dataset_v2))
    reviewed_rejected = 0
    if reviewed_dir is not None:
        sources.extend(iter_reviewed_samples(reviewed_dir))

    # Orphan labels are audited explicitly.
    for source, labels_dir, images_dir in (
        [("v2", dataset_v2 / s / "labels", dataset_v2 / s / "images") for s in ("train", "val", "test")]
        + ([("reviewed", reviewed_dir / "labels", reviewed_dir / "images")] if reviewed_dir else [])
    ):
        if not labels_dir.is_dir():
            continue
        for label in sorted(labels_dir.glob("*.txt")):
            if not any((images_dir / (label.stem + ext)).exists() for ext in IMAGE_EXTENSIONS):
                rejected.append({"source": source, "path": str(label), "reason": "orphan_label"})

    for source, original_split, image, label in sources:
        source_counts[source] += 1
        issue = readable_image(image)
        if issue is None and not label.exists():
            issue = "missing_label"
        boxes = None
        if issue is None:
            boxes, issue = parse_label(label, None)
        if issue:
            rejected.append({"source": source, "source_split": original_split, "path": str(image), "reason": issue})
            if source == "reviewed":
                reviewed_rejected += 1
            continue
        digest = sha256_file(image)
        if digest in seen_sha:
            duplicates.append(
                {"kind": "exact", "sha256": digest, "retained": seen_sha[digest], "duplicate": str(image), "source": source}
            )
            continue
        dh = dhash(image)
        if dh is None:
            rejected.append({"source": source, "source_split": original_split, "path": str(image), "reason": "unhashable_image"})
            continue
        seen_sha[digest] = str(image)
        safe_name = f"{source}_{original_split}_{digest[:16]}_{image.stem[:60]}{image.suffix.lower()}"
        sample = Sample(source, original_split, image, safe_name, digest, dh, boxes or [])
        accepted.append(sample)
        flags.update(quality_flags(sample.boxes))

    groups = group_near_duplicates(accepted)
    for group in groups:
        if len(group) > 1:
            keeper = group[0]
            for member in group[1:]:
                duplicates.append(
                    {"kind": "near", "retained": str(keeper.image), "duplicate": str(member.image),
                     "source": member.source, "hamming": hamming(keeper.dhash, member.dhash)}
                )

    splits = split_groups(groups, seed)
    for split, values in splits.items():
        for sample in values:
            manifest.append(
                {
                    "split": split,
                    "name": sample.name,
                    "source": sample.source,
                    "source_split": sample.source_split,
                    "original_image": str(sample.image),
                    "sha256": sample.sha256,
                    "dhash": f"{sample.dhash:016x}",
                    "group_size": next(len(g) for g in groups if sample in g),
                    "boxes": len(sample.boxes),
                }
            )

    report = {
        "dataset": "PlasticSense Dataset V3",
        "seed": seed,
        "materialized": materialize,
        "source_data": {
            "v2_images": source_counts["v2"],
            "reviewed_images": source_counts["reviewed"],
            "reviewed_rejected": reviewed_rejected,
            "initial_combined_pool": sum(source_counts.values()),
        },
        "accepted_images": len(accepted),
        "rejected_records": len(rejected),
        "exact_duplicates": sum(d["kind"] == "exact" for d in duplicates),
        "near_duplicate_images": sum(d["kind"] == "near" for d in duplicates),
        "near_duplicate_groups": sum(1 for g in groups if len(g) > 1),
        "near_dup_hamming_threshold": NEAR_DUP_HAMMING,
        "quality_thresholds": QUALITY_THRESHOLDS,
        "quality_flags": dict(flags),
        "distribution": distribution(splits),
        "notes": [
            "Near-duplicate grouping uses a 64-bit dHash with an all-pairs Hamming comparison (transitive union-find).",
            "Whole near-duplicate groups are assigned to a single split to prevent object leakage.",
            "Empty/background images are distributed across all splits.",
            "Class IDs are canonical and never remapped; uncertain objects must be reviewed manually.",
        ],
    }
    report["quality_flags"]["empty_labels"] = sum(s.is_background for s in accepted)

    if materialize:
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
        audit_dir = output_dir.parent / "audit_v3"
        for split, values in splits.items():
            for folder in (output_dir / split / "images", output_dir / split / "labels"):
                folder.mkdir(parents=True, exist_ok=True)
            for sample in values:
                shutil.copy2(sample.image, output_dir / split / "images" / sample.name)
                (output_dir / split / "labels" / f"{Path(sample.name).stem}.txt").write_text(
                    "".join(f"{c} {xc:.8g} {yc:.8g} {w:.8g} {h:.8g}\n" for c, xc, yc, w, h in sample.boxes),
                    encoding="utf-8",
                )
        (output_dir / "data.yaml").write_text(
            f"path: {output_dir.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n\n"
            "names:\n  0: PET\n  1: HDPE\n  2: PVC\n  3: LDPE\n  4: PP\n  5: PS\n",
            encoding="utf-8",
        )
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "dataset_v3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "dataset_v3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "duplicates.json").write_text(json.dumps(duplicates, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "rejected_files.json").write_text(json.dumps(rejected, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "dataset_v3_report.txt").write_text(render_report(report), encoding="utf-8")
    return report


def render_report(report: Dict) -> str:
    lines = ["PlasticSense Dataset V3", "=" * 23, "", "SOURCE DATA", json.dumps(report["source_data"], indent=2),
             "", f"Accepted images: {report['accepted_images']}", f"Rejected records: {report['rejected_records']}",
             f"Exact duplicates: {report['exact_duplicates']}", f"Near-duplicate images: {report['near_duplicate_images']}",
             f"Near-duplicate groups: {report['near_duplicate_groups']}", "", "CLASS DISTRIBUTION"]
    for name, data in report["distribution"]["classes"].items():
        lines.append(f"{name}: images={data['images']} boxes={data['boxes']} percentage={data['percentage']}%")
    lines += ["", "SPLITS"]
    for split, data in report["distribution"]["splits"].items():
        lines.append(f"{split}: {data['images']} images ({data['background_images']} background)")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build audited PlasticSense Dataset V3.")
    parser.add_argument("--dataset-v2", type=Path, default=Path("ml/dataset_v2"))
    parser.add_argument("--reviewed-dir", type=Path, default=None,
                        help="Optional directory with manually reviewed images/ and labels/.")
    parser.add_argument("--output-dir", type=Path, default=Path("ml/dataset_v3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--materialize", action="store_true",
                        help="Write ml/dataset_v3. Without this the run is a dry run (report only).")
    args = parser.parse_args()

    report = build(args.dataset_v2, args.reviewed_dir, args.output_dir, args.seed, args.materialize)
    print(render_report(report), end="")
    print("MATERIALIZED." if args.materialize else "DRY RUN: no dataset files were written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
