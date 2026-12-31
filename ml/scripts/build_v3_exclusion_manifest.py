#!/usr/bin/env python3
"""Build ml/reports/v3/excluded_samples.csv (Phases A+B).

Read-only with respect to every dataset. Combines:

* V2 validation errors (from phase_a_dataset_audit.json, expected 0),
* every image of the extra Kaggle "Plastic types" classification set, each with
  the reason it is excluded from the V3 *detection* dataset (primarily: it has
  no bounding-box annotations at all) plus secondary flags (degenerate size,
  exact duplicate, cross-class near-duplicate conflict, near-duplicate overlap
  with V2).

No image is deleted or modified; this is a decision record only.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KAGGLE_AUDIT = ROOT / "ml" / "audit_v3" / "kaggle_plastic_types_inspection"


def load_duplicate_flags() -> dict[str, str]:
    flags: dict[str, str] = {}
    path = KAGGLE_AUDIT / "exact_duplicates_V1.csv"
    with path.open() as fh:
        for row in csv.DictReader(fh):
            paths = row["paths"].split(";")
            for p in paths[1:]:
                flags[p.strip()] = "exact_duplicate_extra"
    return flags


def load_cross_class_flags() -> dict[str, str]:
    flags: dict[str, str] = {}
    path = KAGGLE_AUDIT / "near_duplicate_within_kaggle_V1.csv"
    with path.open() as fh:
        for row in csv.DictReader(fh):
            classes = set(row["classes"].split("|"))
            if len(classes) > 1:
                for p in row["paths"].split(";"):
                    flags[p.strip()] = "cross_class_near_duplicate_conflict"
    return flags


def load_v2_overlap_flags() -> dict[str, str]:
    flags: dict[str, str] = {}
    path = KAGGLE_AUDIT / "v2_overlap_V1.csv"
    with path.open() as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) < 6 or row[0].startswith("#"):
                continue
            kaggle_path = row[0].strip()
            flags[kaggle_path] = row[2].strip()
    return flags


def main() -> int:
    out = ROOT / "ml" / "reports" / "v3" / "excluded_samples.csv"

    rows: list[dict] = []

    # --- V2 validation errors (invalid records only) ---
    audit = json.loads((ROOT / "ml" / "reports" / "v3" / "phase_a_dataset_audit.json").read_text())
    for err in audit["errors"]:
        rows.append({
            "source": "dataset_v2",
            "path": err["path"],
            "label": "",
            "width": "",
            "height": "",
            "primary_reason": err["reason"],
            "secondary_flag": "",
            "v2_overlap_path": "",
            "note": "invalid record, not eligible for V3",
        })

    # --- Kaggle classification set: every image excluded from detection ---
    dup = load_duplicate_flags()
    conflict = load_cross_class_flags()
    overlap = load_v2_overlap_flags()

    with (KAGGLE_AUDIT / "image_integrity_V1.csv").open() as fh:
        for row in csv.DictReader(fh):
            rel = row["path"].strip()
            w = int(row["width"]) if row["width"].isdigit() else 0
            h = int(row["height"]) if row["height"].isdigit() else 0
            if row["status"] != "OK":
                primary = f"corrupt_image:{row['status']}"
            elif w == 1 and h == 1:
                primary = "degenerate_1x1_image"
            elif min(w, h) <= 32:
                primary = "degenerate_dimension_le_32px"
            else:
                primary = "classification_only_no_detection_annotations"
            secondary = []
            if rel in dup:
                secondary.append(dup[rel])
            if rel in conflict:
                secondary.append(conflict[rel])
            if rel in overlap:
                secondary.append("near_duplicate_of_dataset_v2")
            rows.append({
                "source": "kaggle_plastic_types",
                "path": rel,
                "label": row["class"],
                "width": w,
                "height": h,
                "primary_reason": primary,
                "secondary_flag": ",".join(secondary),
                "v2_overlap_path": overlap.get(rel, ""),
                "note": "folder label is weak supervision; no bounding boxes; excluded from V3 detection",
            })

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "source", "path", "label", "width", "height",
            "primary_reason", "secondary_flag", "v2_overlap_path", "note",
        ])
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["primary_reason"]] += 1
    print(f"wrote {out} ({len(rows)} rows)")
    for reason, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {count:5d}  {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
