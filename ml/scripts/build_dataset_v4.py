#!/usr/bin/env python3
"""Build an audited PlasticSense Dataset V4 from the original (read-only) sources.

Why V4 exists
--------------
V3 was built *from V2*, so it inherited V2's random train/val/test assignment.
The V3 phase-A audit then proved that 190 near-duplicate groups straddle
train/val/test boundaries, which makes every V2/V3 metric optimistic and
therefore unusable as an honest baseline.

V4 therefore rebuilds the dataset **from the original sources** and assigns
whole near-duplicate groups to a single split. It also adds real-world data
that was verified source-by-source (licence, modality, annotation format and
class mapping) instead of guessing.

Sources (all read-only, never modified by this script)
------------------------------------------------------
``roboflow_v19``
    Roboflow project ``nurina-kurnia-idmpn/plastic-waste-vd6dj`` version 19
    (CC BY 4.0). 8868 files. Six polymer classes in Roboflow order
    ``HDPE, LDPE, PETE, PP, PS, PVC`` -> remapped to the canonical
    ``0:PET 1:HDPE 2:PVC 3:LDPE 4:PP 5:PS``.
``master``
    ``ml/dataset/master`` - the local pre-existing pool, already canonical.
``taco``
    TACO (Trash Annotations in Context), CC BY 4.0, COCO annotations.
    * ``Styrofoam piece``    -> PS  (expanded polystyrene - unambiguous)
    * ``Polypropylene bag``  -> PP  (unambiguous)
    Images whose annotations contain *only* clearly non-plastic categories
    become background negatives. Every other TACO image is held out as an
    ambiguous/unsupported distractor and is **never** trained on, because its
    polymer identity cannot be established from the annotation.
``plastic_codes``
    ``aytvill/plastic-recycling-codes`` (MIT). Only the ``8_no_plastic`` folder
    is usable as a background negative; the polymer folders carry no bounding
    boxes, and ``7_other_resins`` is kept as an unsupported-plastic distractor.

Rules that are never violated here
----------------------------------
* No label is ever invented. A box only exists in V4 when a source annotation
  states the object's category.
* No class id outside ``0..5`` is ever written.
* An image with any ambiguous plastic category is not used as a negative
  either: unannotated plastic would teach the model to ignore plastic.
* The script refuses to overwrite an existing output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset_v3 import (  # noqa: E402  (path shim above is required)
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    NEAR_DUP_HAMMING,
    QUALITY_THRESHOLDS,
    Sample,
    distribution,
    dhash,
    group_near_duplicates,
    hamming,
    parse_label,
    quality_flags,
    readable_image,
    sha256_file,
    split_groups,
)

# Roboflow v19 class id -> canonical class id.
V19_REMAP = {0: 1, 1: 3, 2: 0, 3: 4, 4: 5, 5: 2}

# --------------------------------------------------------------------------- #
# TACO category policy (verified against ml/raw_datasets/taco/annotations.json)
# --------------------------------------------------------------------------- #
TACO_POLYMER_CATEGORIES = {
    57: ("Styrofoam piece", 5),    # expanded polystyrene -> PS
    41: ("Polypropylene bag", 4),  # -> PP
}
# Categories that are certainly NOT one of the six target polymers. Used only
# when they are the *only* thing in the frame.
TACO_NEGATIVE_CATEGORIES = {
    0,   # Aluminium foil
    6,   # Glass bottle
    8,   # Metal bottle cap
    9,   # Broken glass
    10,  # Food Can
    11,  # Aerosol
    12,  # Drink can
    13,  # Toilet tube
    14,  # Other carton
    16,  # Drink carton
    17,  # Corrugated carton
    18,  # Meal carton
    19,  # Pizza box
    20,  # Paper cup
    23,  # Glass cup
    25,  # Food waste
    26,  # Glass jar
    28,  # Metal lid
    30,  # Magazine paper
    31,  # Tissues
    32,  # Wrapping paper
    33,  # Normal paper
    34,  # Paper bag
    50,  # Pop tab
    52,  # Scrap metal
    56,  # Paper straw
}

# plastic_codes folders
PLASTIC_CODES_NEGATIVE_FOLDER = "8_no_plastic"
PLASTIC_CODES_DISTRACTOR_FOLDER = "7_other_resins"


class SourceSample:
    """A candidate sample before validation."""

    __slots__ = ("source", "source_split", "image", "label", "remap", "role", "boxes")

    def __init__(self, source: str, source_split: str, image: Path, label: Optional[Path],
                 remap: Optional[Dict[int, int]], role: str = "train",
                 boxes: Optional[List[Tuple[int, float, float, float, float]]] = None) -> None:
        self.source = source
        self.source_split = source_split
        self.image = image
        self.label = label
        self.remap = remap
        self.role = role  # "train" | "holdout"
        self.boxes = boxes or []


def iter_roboflow_samples(root: Path) -> Iterable[SourceSample]:
    for split in ("train", "valid", "test"):
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        if not images_dir.is_dir():
            continue
        for image in sorted(p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
            yield SourceSample("roboflow_v19", split, image, labels_dir / f"{image.stem}.txt", V19_REMAP)


def iter_master_samples(root: Path) -> Iterable[SourceSample]:
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir():
        return
    for image in sorted(p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        yield SourceSample("master", "candidate", image, labels_dir / f"{image.stem}.txt", None)


def iter_plastic_codes_samples(root: Path) -> Iterable[SourceSample]:
    """Background negatives from the ``8_no_plastic`` folder (MIT licence)."""
    negative_dir = root / PLASTIC_CODES_NEGATIVE_FOLDER
    if not negative_dir.is_dir():
        return
    for image in sorted(p for p in negative_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        # An empty label file is the annotation for "no plastic in this image".
        yield SourceSample("plastic_codes", "no_plastic", image, None, None)


def load_taco_samples(root: Path) -> Tuple[List[SourceSample], List[Dict]]:
    """Translate TACO COCO annotations into YOLO samples.

    Returns (train_candidates, holdout_records).
    """
    annotations_path = root / "annotations.json"
    if not annotations_path.is_file():
        return [], []
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    categories = {int(c["id"]): c["name"] for c in data.get("categories", [])}
    images = {int(i["id"]): i for i in data.get("images", [])}
    by_image: Dict[int, List[Dict]] = defaultdict(list)
    for ann in data.get("annotations", []):
        by_image[int(ann["image_id"])].append(ann)

    train_candidates: List[SourceSample] = []
    holdout: List[Dict] = []
    for image_id, image_rec in images.items():
        file_name = image_rec.get("file_name", "")
        image_path = root / file_name
        if not image_path.is_file():
            continue
        anns = by_image.get(image_id, [])
        if not anns:
            continue
        cat_ids = {int(a["category_id"]) for a in anns}
        if cat_ids.issubset(TACO_NEGATIVE_CATEGORIES):
            # Only clearly non-plastic objects in the frame -> background negative.
            train_candidates.append(SourceSample("taco", "negative", image_path, None, None))
            continue
        if cat_ids.issubset(set(TACO_POLYMER_CATEGORIES)):
            boxes: List[Tuple[int, float, float, float, float]] = []
            width = float(image_rec["width"])
            height = float(image_rec["height"])
            for ann in anns:
                name, cls = TACO_POLYMER_CATEGORIES[int(ann["category_id"])]
                x, y, w, h = [float(v) for v in ann["bbox"]]
                if w <= 0 or h <= 0 or width <= 0 or height <= 0:
                    continue
                boxes.append((cls, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height))
            if boxes:
                train_candidates.append(
                    SourceSample("taco", "polymer", image_path, None, None, "train", boxes=boxes)
                )
            continue
        # Everything else is ambiguous: keep it out of training entirely.
        holdout.append(
            {
                "source": "taco",
                "image": str(image_path),
                "categories": sorted({categories.get(c, str(c)) for c in cat_ids}),
                "reason": "ambiguous_plastic_or_unlabelled_content",
            }
        )
    return train_candidates, holdout


def iter_plastic_codes_holdout(root: Path) -> List[Dict]:
    """Unsupported-plastic distractors: plastics that are NOT one of the six."""
    records: List[Dict] = []
    distractor_dir = root / PLASTIC_CODES_DISTRACTOR_FOLDER
    if not distractor_dir.is_dir():
        return records
    for image in sorted(p for p in distractor_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        records.append(
            {
                "source": "plastic_codes",
                "image": str(image),
                "categories": [PLASTIC_CODES_DISTRACTOR_FOLDER],
                "reason": "unsupported_plastic_resin",
            }
        )
    return records


def build(
    roboflow_root: Path,
    master_root: Path,
    taco_root: Path,
    plastic_codes_root: Path,
    output_dir: Path,
    seed: int = 42,
    materialize: bool = False,
) -> Dict:
    rejected: List[Dict] = []
    duplicates: List[Dict] = []
    manifest: List[Dict] = []
    flags: Counter = Counter()
    source_counts: Counter = Counter()

    taco_train, taco_holdout = load_taco_samples(taco_root)
    holdout_records = taco_holdout + iter_plastic_codes_holdout(plastic_codes_root)

    sources: List[SourceSample] = []
    sources.extend(iter_roboflow_samples(roboflow_root))
    sources.extend(iter_master_samples(master_root))
    sources.extend(iter_plastic_codes_samples(plastic_codes_root))
    sources.extend(taco_train)

    seen_sha: Dict[str, str] = {}
    accepted: List[Sample] = []

    for candidate in sources:
        source_counts[candidate.source] += 1
        issue = readable_image(candidate.image)
        boxes: List[Tuple[int, float, float, float, float]] = []
        if issue is None:
            if candidate.source == "taco":
                boxes = list(candidate.boxes)
                if candidate.source_split == "negative" and boxes:
                    issue = "taco_negative_violation"
            elif candidate.label is not None:
                if not candidate.label.exists():
                    issue = "missing_label"
                else:
                    parsed, issue = parse_label(candidate.label, candidate.remap)
                    boxes = parsed or []
        if issue:
            rejected.append(
                {
                    "source": candidate.source,
                    "source_split": candidate.source_split,
                    "path": str(candidate.image),
                    "reason": issue,
                }
            )
            continue

        digest = sha256_file(candidate.image)
        if digest in seen_sha:
            duplicates.append(
                {
                    "kind": "exact",
                    "sha256": digest,
                    "retained": seen_sha[digest],
                    "duplicate": str(candidate.image),
                    "source": candidate.source,
                }
            )
            continue
        dh = dhash(candidate.image)
        if dh is None:
            rejected.append(
                {
                    "source": candidate.source,
                    "source_split": candidate.source_split,
                    "path": str(candidate.image),
                    "reason": "unhashable_image",
                }
            )
            continue
        seen_sha[digest] = str(candidate.image)
        safe_name = (
            f"{candidate.source}_{candidate.source_split}_{digest[:16]}"
            f"_{candidate.image.stem[:56]}{candidate.image.suffix.lower()}"
        )
        sample = Sample(candidate.source, candidate.source_split, candidate.image, safe_name, digest, dh, boxes)
        accepted.append(sample)
        flags.update(quality_flags(sample.boxes))

    groups = group_near_duplicates(accepted)
    group_id: Dict[int, int] = {}
    for index, group in enumerate(groups):
        for member in group:
            group_id[id(member)] = index

    for group in groups:
        if len(group) > 1:
            keeper = group[0]
            for member in group[1:]:
                duplicates.append(
                    {
                        "kind": "near",
                        "retained": str(keeper.image),
                        "duplicate": str(member.image),
                        "source": member.source,
                        "hamming": hamming(keeper.dhash, member.dhash),
                    }
                )

    splits = split_groups(groups, seed)
    # Leakage audit: a near-duplicate group must never span two splits.
    group_splits: Dict[int, set] = defaultdict(set)
    for split, values in splits.items():
        for sample in values:
            group_splits[group_id[id(sample)]].add(split)
    leaking_groups = {gid: sorted(s) for gid, s in group_splits.items() if len(s) > 1}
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
                    "group_id": group_id[id(sample)],
                    "group_size": len(groups[group_id[id(sample)]]),
                    "boxes": len(sample.boxes),
                }
            )

    report = {
        "dataset": "PlasticSense Dataset V4",
        "seed": seed,
        "materialized": materialize,
        "sources": {
            "roboflow_v19": {
                "path": str(roboflow_root),
                "licence": "CC BY 4.0",
                "class_remap": V19_REMAP,
                "images_seen": source_counts["roboflow_v19"],
            },
            "master": {
                "path": str(master_root),
                "licence": "local pool, unknown provenance",
                "images_seen": source_counts["master"],
            },
            "taco": {
                "path": str(taco_root),
                "licence": "CC BY 4.0",
                "polymer_categories": {str(k): v[0] for k, v in TACO_POLYMER_CATEGORIES.items()},
                "negative_category_count": len(TACO_NEGATIVE_CATEGORIES),
                "images_seen": source_counts["taco"],
                "holdout_images": len(taco_holdout),
            },
            "plastic_codes": {
                "path": str(plastic_codes_root),
                "licence": "MIT",
                "negative_folder": PLASTIC_CODES_NEGATIVE_FOLDER,
                "images_seen": source_counts["plastic_codes"],
                "holdout_images": len(holdout_records) - len(taco_holdout),
            },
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
        "holdout": {
            "total": len(holdout_records),
            "by_reason": dict(Counter(r["reason"] for r in holdout_records)),
        },
        "leakage_audit": {
            "groups_spanning_multiple_splits": len(leaking_groups),
            "examples": dict(list(leaking_groups.items())[:10]),
            "near_dup_groups": sum(1 for g in groups if len(g) > 1),
        },
        "source_split_matrix": {
            source: dict(Counter(s for s, values in splits.items() for v in values if v.source == source))
            for source in sorted(source_counts)
        },
        "notes": [
            "Rebuilt from the ORIGINAL sources (not from V2/V3) so the split can be redone without inherited leakage.",
            "Whole near-duplicate groups (dHash Hamming <= 6, transitive) are assigned to exactly one split.",
            "TACO contributes only unambiguous annotations; ambiguous plastic frames are held out, never trained on.",
            "plastic_codes contributes only the 8_no_plastic folder; its polymer folders have no bounding boxes.",
            "Class IDs are canonical 0..5 and are never remapped inside V4.",
        ],
    }
    report["quality_flags"]["empty_labels"] = sum(s.is_background for s in accepted)

    if materialize:
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
        audit_dir = output_dir.parent / "audit_v4"
        for split, values in splits.items():
            for folder in (output_dir / split / "images", output_dir / split / "labels"):
                folder.mkdir(parents=True, exist_ok=True)
            for sample in values:
                shutil.copy2(sample.image, output_dir / split / "images" / sample.name)
                (output_dir / split / "labels" / f"{Path(sample.name).stem}.txt").write_text(
                    "".join(f"{c} {xc:.8g} {yc:.8g} {w:.8g} {h:.8g}\n" for c, xc, yc, w, h in sample.boxes),
                    encoding="utf-8",
                )
        # Held-out distractors: never trained on, used to measure false positives
        # on unsupported / ambiguous material.
        holdout_dir = output_dir / "holdout"
        holdout_dir.mkdir(parents=True, exist_ok=True)
        with (holdout_dir / "holdout_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["source", "image", "categories", "reason"])
            writer.writeheader()
            for record in holdout_records:
                writer.writerow(
                    {
                        "source": record["source"],
                        "image": record["image"],
                        "categories": "|".join(record["categories"]),
                        "reason": record["reason"],
                    }
                )
        (output_dir / "data.yaml").write_text(
            f"path: {output_dir.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n\n"
            "names:\n  0: PET\n  1: HDPE\n  2: PVC\n  3: LDPE\n  4: PP\n  5: PS\n",
            encoding="utf-8",
        )
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "dataset_v4_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "dataset_v4_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "duplicates.json").write_text(json.dumps(duplicates, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "rejected_files.json").write_text(json.dumps(rejected, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "holdout_records.json").write_text(json.dumps(holdout_records, indent=2) + "\n", encoding="utf-8")
        with (audit_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
            writer.writeheader()
            writer.writerows(manifest)
    return report


def render_report(report: Dict) -> str:
    lines = [
        "PlasticSense Dataset V4",
        "=" * 23,
        "",
        "SOURCES",
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "class_remap"} for k, v in report["sources"].items()}, indent=2),
        "",
        f"Accepted images: {report['accepted_images']}",
        f"Rejected records: {report['rejected_records']}",
        f"Exact duplicates: {report['exact_duplicates']}",
        f"Near-duplicate images: {report['near_duplicate_images']}",
        f"Near-duplicate groups: {report['near_duplicate_groups']}",
        "",
        "CLASS DISTRIBUTION",
    ]
    for name, data in report["distribution"]["classes"].items():
        lines.append(f"{name}: images={data['images']} boxes={data['boxes']} percentage={data['percentage']}%")
    lines += ["", "SPLITS"]
    for split, data in report["distribution"]["splits"].items():
        lines.append(f"{split}: {data['images']} images ({data['background_images']} background)")
    lines += ["", "HOLDOUT", json.dumps(report["holdout"], indent=2)]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build audited PlasticSense Dataset V4.")
    parser.add_argument("--roboflow-root", type=Path, default=Path.home() / "Downloads/plastic-v19")
    parser.add_argument("--master-root", type=Path, default=Path("ml/dataset/master"))
    parser.add_argument("--taco-root", type=Path, default=Path("ml/raw_datasets/taco"))
    parser.add_argument("--plastic-codes-root", type=Path, default=Path("ml/raw_datasets/plastic_codes"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml/dataset_v4"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args()

    report = build(
        args.roboflow_root,
        args.master_root,
        args.taco_root,
        args.plastic_codes_root,
        args.output_dir,
        args.seed,
        args.materialize,
    )
    print(render_report(report), end="")
    print("MATERIALIZED." if args.materialize else "DRY RUN: no dataset files were written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
