"""
Unit & Pipeline Smoke Tests for AI Recycling Phase 1.

Tests dataset validation, 70/20/10 split reproducibility, and end-to-end
execution of train -> evaluate -> inference with YOLO11n on CPU.
"""

import json
import shutil
import tempfile
from pathlib import Path

import pytest
import yaml

from ml.scripts.evaluate import evaluate_model
from ml.scripts.inference import run_inference
from ml.scripts.prepare_dataset import (
    generate_smoke_test_dataset,
    load_yaml_config,
    split_dataset,
    validate_dataset,
)
from ml.scripts.train import train_model


@pytest.fixture(scope="module")
def temp_workspace():
    """Creates a temporary workspace for isolated test execution."""
    temp_dir = tempfile.mkdtemp(prefix="ai_recycling_test_")
    ws = Path(temp_dir)
    raw_images = ws / "raw" / "images"
    raw_labels = ws / "raw" / "labels"
    data_yaml = ws / "data.yaml"

    class_names = {
        0: "PET",
        1: "HDPE",
        2: "PVC",
        3: "LDPE",
        4: "PP",
        5: "PS",
    }

    config = {
        "path": str(ws),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": class_names,
    }

    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.dump(config, f)

    # Generate small smoke test dataset (16 samples)
    generate_smoke_test_dataset(raw_images, raw_labels, class_names, num_samples=16)

    # Initial split so train/val/test are populated
    split_dataset(raw_images, raw_labels, ws, train_ratio=0.70, val_ratio=0.20, test_ratio=0.10, seed=42)

    yield {
        "ws": ws,
        "raw_images": raw_images,
        "raw_labels": raw_labels,
        "data_yaml": data_yaml,
        "class_names": class_names,
    }

    shutil.rmtree(temp_dir, ignore_errors=True)


def test_load_yaml_config(temp_workspace):
    config = load_yaml_config(temp_workspace["data_yaml"])
    assert "names" in config
    assert len(config["names"]) == 6


def test_validate_dataset_smoke(temp_workspace):
    report = validate_dataset(
        raw_images_dir=temp_workspace["raw_images"],
        raw_labels_dir=temp_workspace["raw_labels"],
        class_names=temp_workspace["class_names"],
    )

    assert report.total_images == 16
    assert report.corrupt_images == 0
    assert report.invalid_bboxes == 0
    assert report.is_valid is True


def test_split_dataset_reproducibility(temp_workspace):
    counts = split_dataset(
        raw_images_dir=temp_workspace["raw_images"],
        raw_labels_dir=temp_workspace["raw_labels"],
        dataset_root=temp_workspace["ws"],
        train_ratio=0.70,
        val_ratio=0.20,
        test_ratio=0.10,
        seed=42,
    )

    assert counts["train"] > 0
    assert counts["val"] > 0
    assert counts["test"] > 0
    assert (counts["train"] + counts["val"] + counts["test"]) == 16

    # Check directories exist and have files
    train_imgs = list((temp_workspace["ws"] / "train" / "images").glob("*.jpg"))
    train_lbls = list((temp_workspace["ws"] / "train" / "labels").glob("*.txt"))
    assert len(train_imgs) == counts["train"]
    assert len(train_lbls) == counts["train"]


def test_pipeline_smoke_train_eval_inference(temp_workspace):
    """
    Executes a 1-epoch smoke train, evaluation, and inference on CPU to ensure
    there are no crashes, type errors, or broken imports.
    """
    ws = temp_workspace["ws"]
    runs_dir = ws / "runs"
    data_yaml = temp_workspace["data_yaml"]

    # 1. Smoke Train (1 epoch, CPU, small batch)
    best_weights = train_model(
        data_yaml=data_yaml,
        model_name="yolo11n.pt",
        epochs=1,
        batch_size=4,
        imgsz=320,
        device="cpu",
        workers=0,
        project_dir=runs_dir,
        experiment_name="smoke_test_run",
        seed=42,
    )

    assert best_weights.exists()

    # 2. Smoke Evaluation
    eval_results = evaluate_model(
        weights_path=best_weights,
        data_yaml=data_yaml,
        split="test",
        imgsz=320,
        batch_size=4,
        device="cpu",
        project_dir=runs_dir,
        name="smoke_eval",
    )

    assert "overall" in eval_results
    assert "mAP50" in eval_results["overall"]

    # 3. Smoke Inference
    test_img = next((ws / "test" / "images").glob("*.jpg"))
    infer_results = run_inference(
        weights_path=best_weights,
        source=test_img,
        conf_threshold=0.01,
        device="cpu",
        imgsz=320,
        save_dir=runs_dir / "smoke_infer",
    )

    assert len(infer_results) == 1
    assert "detections" in infer_results[0]
