import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from build_dataset_v2 import CLASS_NAMES, V19_REMAP, Sample, build, deterministic_split, parse_label


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), "white").save(path)


def make_sources(tmp_path, labels=("0 0.5 0.5 0.5 0.5\n",), v19_labels=("2 0.5 0.5 0.5 0.5\n",)):
    existing = tmp_path / "candidate"; v19 = tmp_path / "v19"
    make_image(existing / "images" / "same.jpg")
    (existing / "labels").mkdir(parents=True); (existing / "labels" / "same.txt").write_text(labels[0])
    for split in ("train", "valid", "test"):
        (v19 / split / "images").mkdir(parents=True); (v19 / split / "labels").mkdir(parents=True)
    make_image(v19 / "train" / "images" / "same.jpg")
    (v19 / "train" / "labels" / "same.txt").write_text(v19_labels[0])
    return existing, v19


def test_v19_class_remapping(tmp_path):
    label = tmp_path / "x.txt"; label.write_text("0 .5 .5 .1 .1\n2 .5 .5 .1 .1\n5 .5 .5 .1 .1\n")
    boxes, error = parse_label(label, V19_REMAP)
    assert error is None and [box[0] for box in boxes] == [1, 0, 2]


@pytest.mark.parametrize("text", ["0 0.5 0.5 0.2\n", "0 hi .5 .1 .1\n"])
def test_label_validation(text, tmp_path):
    p = tmp_path / "x.txt"; p.write_text(text)
    assert parse_label(p)[0] is None


def test_invalid_class_and_coordinate_detection(tmp_path):
    p = tmp_path / "x.txt"; p.write_text("9 .5 .5 .1 .1\n")
    assert "invalid_class" in parse_label(p)[1]
    p.write_text("0 1.2 .5 .1 .1\n")
    assert "invalid_coordinate" in parse_label(p)[1]


def test_collision_dry_run_and_sources_untouched(tmp_path):
    existing, v19 = make_sources(tmp_path)
    out = tmp_path / "out"; before = (existing / "images" / "same.jpg").read_bytes()
    report = build(existing, v19, out, dry_run=True)
    assert not out.exists() and (existing / "images" / "same.jpg").read_bytes() == before
    assert report["exact_duplicates"] == 1


def test_deterministic_split_and_no_cross_split_duplicates(tmp_path):
    existing, v19 = make_sources(tmp_path)
    for i in range(1, 12):
        make_image(existing / "images" / f"x{i}.jpg")
        (existing / "labels" / f"x{i}.txt").write_text(f"{i % 6} .5 .5 .1 .1\n")
    report = build(existing, v19, tmp_path / "out", seed=42)
    assert sum(x["images"] for x in report["distribution"]["splits"].values()) == report["accepted_images"]
    names = []
    for split in ("train", "val", "test"):
        names += [p.name for p in (tmp_path / "out" / split / "images").iterdir()]
    assert len(names) == len(set(names))


def test_deterministic_splitting_is_repeatable(tmp_path):
    label = tmp_path / "label.txt"; label.write_text("0 .5 .5 .1 .1\n")
    samples = [Sample("test", "x", label, label, f"sample_{i}.jpg", str(i), [(i % 6, .5, .5, .1, .1)]) for i in range(20)]
    first = deterministic_split(samples, 42)
    second = deterministic_split(samples, 42)
    assert {key: [sample.name for sample in value] for key, value in first.items()} == {key: [sample.name for sample in value] for key, value in second.items()}


def test_data_yaml_mapping_and_malformed_reported(tmp_path):
    existing, v19 = make_sources(tmp_path, labels=("bad label\n",))
    out = tmp_path / "out"; build(existing, v19, out)
    assert "0: PET" in (out / "data.yaml").read_text()
    rejected = json.loads((tmp_path / "audit_v2" / "rejected_files.json").read_text())
    assert any("malformed" in entry["reason"] for entry in rejected)
    assert CLASS_NAMES == {0: "PET", 1: "HDPE", 2: "PVC", 3: "LDPE", 4: "PP", 5: "PS"}
