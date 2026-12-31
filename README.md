# AI-Based Plastic Polymer Identification & Recycling Decision System — ML Pipeline (Phase 1)

This repository contains the dataset validation, splitting, YOLO11n training, evaluation, and standalone inference pipeline strictly focused on **Plastic Polymer Identification**.

---

## 1. Plastic Polymer Classification Taxonomy

The system identifies exactly six resin/polymer types:

| Class ID | Polymer Code | Polymer Name | Common Consumer Examples |
| :--- | :--- | :--- | :--- |
| **0** | `PET` | Polyethylene Terephthalate | Water bottles, soda bottles, clear food containers |
| **1** | `HDPE` | High-Density Polyethylene | Milk jugs, detergent bottles, shampoo containers |
| **2** | `PVC` | Polyvinyl Chloride | Pipes, blister packs, clear medical tubing |
| **3** | `LDPE` | Low-Density Polyethylene | Squeeze bottles, plastic bags, shrink wraps |
| **4** | `PP` | Polypropylene | Bottle caps, yogurt tubs, food containers |
| **5** | `PS` | Polystyrene | Disposable cutlery, foam trays, CD jewel cases |

---

## 2. Setup & Environment

Activate the Python virtual environment:

```bash
source .venv/bin/activate
```

*(Dependencies can be verified/re-installed via `pip install -r ml/requirements.txt`)*

---

## 3. Directory Layout

```
ai-recycling/
├── ml/
│   ├── dataset/
│   │   ├── raw/
│   │   │   ├── images/          # Drop your 400-500 un-split polymer images here (.jpg, .png)
│   │   │   └── labels/          # Drop matching YOLO annotations here (.txt)
│   │   ├── train/               # Generated 70% training split
│   │   ├── val/                 # Generated 20% validation split
│   │   ├── test/                # Generated 10% held-out test split
│   │   └── data.yaml            # Dataset configuration & 6 polymer classes
│   ├── decision.py              # Modular Decision Engine & domain models (load cell/ESP32 hooks)
│   ├── detector.py              # Real-time YOLO inference, bounding box & HUD rendering
│   ├── models/                  # Storage for best trained weights (e.g. best.pt)
│   ├── runs/                    # Training runs (yolo11s_polymer_60ep), metrics, snapshots
│   ├── scripts/
│   │   ├── prepare_dataset.py   # Validation & stratified 70/20/10 split
│   │   ├── train.py             # YOLO training script (CPU default, configurable)
│   │   ├── evaluate.py          # Standalone test split evaluation & per-class metrics
│   │   ├── inference.py         # CLI static image inference & structured JSON export
│   │   └── webcam_inference.py  # Real-time laptop webcam inference application
│   └── tests/
│       ├── test_pipeline.py     # Unit and smoke test suite
│       └── test_webcam_inference.py # Webcam app, detector & decision engine tests
└── README.md
```

---

## 4. Workflow for Your Real Dataset (400–500 Images)

### Step 1: Add Your Images and Labels
Place your un-split plastic polymer images and annotations into the raw directories:
- Images: `ml/dataset/raw/images/*.jpg`
- Annotations: `ml/dataset/raw/labels/*.txt`

YOLO label line format: `<class_id> <x_center> <y_center> <width> <height>` (normalized `0.0` to `1.0`, where `class_id` is an integer `0` to `5`).

### Step 2: Validate Dataset Integrity & Check Imbalance
Run validation to check for missing labels, invalid bounding boxes, class distribution, and imbalance warnings without modifying files:

```bash
python3 ml/scripts/prepare_dataset.py --check-only
```

### Step 3: Split Dataset (70% Train / 20% Val / 10% Test)
Run the reproducible stratified partitioner:

```bash
python3 ml/scripts/prepare_dataset.py --seed 42
```

### Step 4: Train YOLO11n / YOLO11s Model
Train the model on CPU or GPU:

```bash
# CPU Training
python3 ml/scripts/train.py --epochs 60 --batch 16 --device cpu

# GPU Training (when CUDA is available)
python3 ml/scripts/train.py --epochs 60 --batch 16 --device 0
```

Best weights will automatically be saved to `ml/models/best.pt` and `ml/runs/yolo11s_polymer_60ep/weights/best.pt`.

### Step 5: Evaluate on Held-Out Test Set
Evaluate the trained model against the 10% test split:

```bash
python3 ml/scripts/evaluate.py --weights ml/runs/yolo11s_polymer_60ep/weights/best.pt --split test --json-output ml/runs/metrics.json
```

### Step 6: Run Standalone Static Image Inference
Test inference on a single image or an entire folder:

```bash
# Single image inference
python3 ml/scripts/inference.py --source path/to/sample.jpg --conf 0.40 --save-dir ml/runs/inference

# Directory batch inference with JSON export
python3 ml/scripts/inference.py --source ml/dataset/test/images --conf 0.40 --json-output ml/runs/inference/results.json
```

---

## 5. Real-Time Laptop Webcam Inference Application

Run live real-time polymer identification using your laptop webcam and the finalized YOLO11s model (`ml/runs/yolo11s_polymer_60ep/weights/best.pt`) with CUDA GPU acceleration:

```bash
python3 ml/scripts/webcam_inference.py
```

### Key Features:
- **Automatic CUDA Acceleration**: Leverages your NVIDIA GPU if available with seamless CPU fallback.
- **6-Class Identification**: Detects `PET`, `HDPE`, `PVC`, `LDPE`, `PP`, and `PS` in real-time.
- **Status Classification**:
  - `VALID`: Displayed in green when one or more recognized polymer classes are detected above threshold.
  - `INVALID / UNKNOWN`: Displayed in red when no recognized polymer meets the confidence threshold.
  - `NO ITEM DETECTED`: the frame contains no candidate object at all - the platform is empty.
  - `UNKNOWN`: an object *is* visible on the platform, but its material could not be established (a sub-threshold candidate was found).
  - `UNSUPPORTED ITEM`: a load was proven on the scale, yet the object is not one of the six supported polymers.
- **Primary Material Resolution**: Detects and displays all objects; highlights the highest-confidence item as the primary material with star badges and accent borders.
- **Real-Time Telemetry**: Real-time smoothed FPS counter, latency display, active device, and detection counts.
- **Configurable Confidence**: Initial threshold is `0.60`, adjustable in real-time or via CLI flags.
- **Modular Hardware Ready**: Designed with callback interfaces to plug directly into future load cell reading, ESP32 bin actuators, and recycling reward logic.

### Interactive Keyboard Controls:
| Key | Action |
| :--- | :--- |
| **`Q`** or **`ESC`** | Quit application cleanly |
| **`+`** / **`=`** / **`K`** | Increase confidence threshold (+0.05) |
| **`-`** / **`_`** / **`J`** | Decrease confidence threshold (-0.05) |
| **`S`** | Capture snapshot frame (`.jpg`) and detection metadata (`.json`) |

### Command-Line Arguments:
```bash
# Custom confidence threshold and specific camera device
python3 ml/scripts/webcam_inference.py --conf 0.65 --source 0

# Video file inference or recording output
python3 ml/scripts/webcam_inference.py --source sample_video.mp4 --record ml/runs/output.mp4

# Headless mode for testing or automation
python3 ml/scripts/webcam_inference.py --headless --max-frames 100
```

---

## 6. Running Unit & Integration Tests

Run the full test suite (including dataset pipeline, decision engine, detector, and webcam application):

```bash
pytest ml/tests/ -v
```
