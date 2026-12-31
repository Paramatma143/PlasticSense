# ♻️ PlasticSense — AI-Powered Plastic Recycling System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![YOLO11s](https://img.shields.io/badge/YOLO-11s-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ESP32](https://img.shields.io/badge/ESP32-IoT-red)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57)
![IEEE](https://img.shields.io/badge/Research-IEEE%20Xplore-blue)

## Overview

PlasticSense is an AI-powered plastic waste identification and
recycling decision system that integrates computer vision,
IoT hardware, automated waste segregation and a digital
incentive mechanism.

The system identifies plastic polymer types using a trained
YOLO11s object detection model and recommends appropriate
mechanical or chemical recycling pathways through a
rule-based decision engine.

Developed as a final-year Computer Science and Engineering
project at HKBK College of Engineering, Bengaluru.

## Key Features

- Real-time plastic polymer detection using YOLO11s
- Six supported polymer categories
- Mechanical and chemical recycling pathway recommendation
- Automated segregation through ESP32-controlled actuators
- Digital weight measurement using HX711 and load cell
- Weight-based incentive calculation
- QR-based customer interaction
- Customer reward wallet and transaction history
- Web-based administration dashboard
- Real-time detection confidence and telemetry
- Unsupported and unknown item handling
- Modular hardware and software architecture

## System Architecture

```mermaid
flowchart TD
    A[Plastic Waste] --> B[Camera]
    B --> C[YOLO11s Detection]
    C --> D[Polymer Identification]
    D --> E[Recycling Decision Engine]
    F[HX711 Load Cell] --> G[ESP32]
    G --> H[FastAPI Backend]
    E --> H
    H --> I[Mechanical Recycling Route]
    H --> J[Chemical Recycling Route]
    H --> K[Unsupported Item Handling]
    H --> L[Incentive Calculation]
    L --> M[Customer Reward Wallet]
    H --> N[SQLite Database]
    H --> O[Admin Dashboard]
    H --> G
    G --> P[Servo and LCD]
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, C++, JavaScript |
| Artificial Intelligence | YOLO11s, Ultralytics, PyTorch |
| Computer Vision | OpenCV |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Database | SQLite |
| Embedded Systems | ESP32, Arduino Framework |
| Hardware Development | PlatformIO |
| Communication | USB Serial |
| Testing | Pytest |

## Supported Polymer Classes

| ID | Polymer | Full Name |
|---|---|---|
| 0 | PET | Polyethylene Terephthalate |
| 1 | HDPE | High-Density Polyethylene |
| 2 | PVC | Polyvinyl Chloride |
| 3 | LDPE | Low-Density Polyethylene |
| 4 | PP | Polypropylene |
| 5 | PS | Polystyrene |

Polymer identification is followed by rule-based recycling
pathway recommendation. Actual recyclability also depends
on contamination, material composition and processing
facility capabilities.

## Machine Learning Pipeline

- Architecture: YOLO11s
- Detection classes: 6
- Dataset size: Approximately 9,000 images
- Dataset sources: Roboflow and Kaggle
- Training split: 70%
- Validation split: 20%
- Testing split: 10%
- Framework: Ultralytics and PyTorch
- Inference: CPU or compatible CUDA GPU

The pipeline includes dataset validation, preprocessing,
training, evaluation and real-time inference.

## Hardware Components

| Component | Purpose |
|---|---|
| ESP32 | Hardware control and communication |
| Webcam | Plastic waste image acquisition |
| Load Cell | Weight measurement |
| HX711 | Load cell signal processing |
| Servo Motor | Waste routing |
| IR Sensor | Object presence detection |
| LCD Display | User feedback |
| Collection Bins | Segregated waste collection |

## System Workflow

1. The user places plastic waste on the intake platform.
2. The camera captures the object.
3. YOLO11s predicts the polymer category.
4. The decision engine recommends a recycling pathway.
5. The load cell measures the object's weight.
6. The backend calculates incentive points.
7. The ESP32 controls the routing mechanism.
8. The system records the transaction and updates rewards.

## Repository Structure

```text
PlasticSense/
├── firmware/
│   ├── src/
│   │   └── main.cpp
│   └── platformio.ini
├── ml/
│   ├── models/
│   ├── scripts/
│   ├── tests/
│   ├── detector.py
│   └── decision.py
├── plasticsense/
│   ├── hardware/
│   ├── portal/
│   ├── services/
│   ├── static/
│   ├── storage/
│   ├── templates/
│   ├── app.py
│   └── config.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
├── run_plasticsense.py
└── README.md
```

## Installation

### Supported Platforms

- Windows 10 / 11
- Linux (Ubuntu, Arch Linux and compatible distributions)
- CPU and compatible NVIDIA CUDA GPU environments

### Clone the Repository

```bash
git clone https://github.com/Paramatma143/PlasticSense.git
cd PlasticSense
```

### Windows Setup (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Start the Application

The following command is applicable to both platforms:

```bash
python run_plasticsense.py --host 127.0.0.1 --port 8080 --camera 0
```

Open the dashboard at http://localhost:8080

### Hardware Configuration

Connect the ESP32 through USB.

**Windows (PowerShell):**

```powershell
$env:PLASTICSENSE_ESP32_PORT = "COM3"
```

**Linux:**

```bash
export PLASTICSENSE_ESP32_PORT=/dev/ttyUSB0
```

Replace the serial port with the actual port assigned to
your ESP32. Camera indexes may also vary between systems.

A compatible Python, PyTorch and driver environment is
required. Windows compatibility is intended but has not
yet been independently verified.

## Testing

The project includes unit and integration tests covering
machine learning, hardware communication, recycling decision
logic, API endpoints and database operations.

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

Further integration and cross-platform testing are pending.


## Project Screenshots

### Application Interface

| Home Page | Home Page - Additional View |
|:---:|:---:|
| ![Home Page](docs/screenshots/Home_page.png) | ![Home Page](docs/screenshots/Home_page2.png) |

### AI Detection and Monitoring

| Live Polymer Detection | Detection History |
|:---:|:---:|
| ![Polymer Detection](docs/screenshots/polymer_detection.png) | ![Detection History](docs/screenshots/detection_history.png) |

### Customer Portal and Incentive System

| Customer Portal | Reward Invoice |
|:---:|:---:|
| ![Customer Portal](docs/screenshots/customer_portal.png) | ![Reward Invoice](docs/screenshots/reward_invoice.png) |

> Screenshots illustrate the PlasticSense software interface.
> In mock mode, hardware operations and weight measurements
> are simulated.

## Research Publication

**PlasticSense: A Decision Logic-Based Software System for
Plastic Waste Identification, Recycling Pathway Recommendation,
and Incentive Calculation**

Published in IEEE Xplore.

Conference: 2026 2nd International Conference on Ambient
Intelligence, Knowledge Informatics and Industrial
Electronics (AIKIIE).

[Read the research paper on IEEE Xplore](https://ieeexplore.ieee.org/document/11708104/)

## Project Team

- A. V. Varshini Suma
- Abinaya S
- Amoghasidda J
- Bushra Sadaf

**Institution:** HKBK College of Engineering, Bengaluru

**Project Guide:** Prof. Ayesha Anjum

## Limitations

- Visual polymer identification may be affected by lighting,
  appearance, contamination and occlusion.
- Recycling recommendations are rule-based and require
  validation against real processing requirements.
- Physical measurements and segregation require connected
  hardware.
- Incentive points represent a prototype reward mechanism,
  not a verified financial payment system.
- The project is an academic prototype, not a
  production-certified recycling system.

## Future Enhancements

- Improved polymer detection accuracy
- Industrial-grade segregation mechanisms
- Cloud-based waste monitoring
- Recycling facility integration
- Scalable customer reward infrastructure
- Improved detection of contaminated and mixed plastics

## Acknowledgements

HKBK College of Engineering, project mentors, research
contributors and the open-source computer vision community.

Dataset and model redistribution remain subject to their
respective licenses and contributor permissions.
