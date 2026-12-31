"""
Configuration and constants for PlasticSense system.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTING_WEIGHTS_PATH = PROJECT_ROOT / "ml" / "models" / "plasticsense_yolo11s_v2_best.pt"
PRODUCTION_WEIGHTS_PATH = (
    PROJECT_ROOT / "ml" / "runs" / "yolo11s_polymer_60ep" / "weights" / "best.pt"
)


def get_weights_path() -> Path:
    """Return the configured development/testing model path.

    Set ``PLASTICSENSE_WEIGHTS_PATH`` to an absolute path, or a path relative
    to the repository root, to select a different checkpoint without editing
    application code.  The V2 checkpoint is the default for testing; the
    previous production checkpoint remains available via
    ``PRODUCTION_WEIGHTS_PATH``.
    """
    configured_path = os.getenv("PLASTICSENSE_WEIGHTS_PATH")
    if not configured_path:
        return TESTING_WEIGHTS_PATH

    weights_path = Path(configured_path).expanduser()
    return weights_path if weights_path.is_absolute() else PROJECT_ROOT / weights_path


WEIGHTS_PATH = get_weights_path()
FALLBACK_WEIGHTS = [
    WEIGHTS_PATH,
    TESTING_WEIGHTS_PATH,
    PRODUCTION_WEIGHTS_PATH,
    PROJECT_ROOT / "ml" / "models" / "best.pt",
    PROJECT_ROOT / "ml" / "runs" / "yolo11n_polymer_60ep" / "weights" / "best.pt",
    PROJECT_ROOT / "yolo11s.pt",
    PROJECT_ROOT / "yolo11n.pt",
]

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "plasticsense.db"

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEMO_IMAGES_DIR = PROJECT_ROOT / "ml" / "dataset" / "test" / "images"

# Runtime Defaults
# Frozen operating point (Phase F): best-F1 confidence threshold on val
# (0.7605 F1 -> conf 0.35, IoU 0.5). Test evaluated once at this point.
# The operating point may be overridden for diagnostics without editing code:
#   PLASTICSENSE_CONF_THRESHOLD=0.25 run_plasticsense.py ...
# Lowering it only changes what the UI treats as a confirmed material; intake
# still requires a fresh frame, a proven load and explicit operator
# confirmation, so a lower threshold never triggers automatic sorting.
DEFAULT_OPERATING_CONF = 0.35


def get_conf_threshold() -> float:
    """Return the inference confidence threshold (env override, clamped)."""
    raw = os.getenv("PLASTICSENSE_CONF_THRESHOLD")
    if raw is None:
        return DEFAULT_OPERATING_CONF
    try:
        value = float(raw)
    except ValueError:
        logging.getLogger("plasticsense.config").warning(
            "Ignoring invalid PLASTICSENSE_CONF_THRESHOLD=%r; using %.2f.",
            raw, DEFAULT_OPERATING_CONF,
        )
        return DEFAULT_OPERATING_CONF
    return max(0.05, min(0.95, value))


DEFAULT_CONF_THRESHOLD = get_conf_threshold()
DEFAULT_IOU_THRESHOLD = 0.45
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000


def get_default_camera_source() -> str:
    """Preferred capture node for the EXTERNAL Logitech webcam.

    Resolution order (never the built-in laptop camera):
      1. ``PLASTICSENSE_CAMERA_SOURCE`` environment override.
      2. Stable ``/dev/v4l/by-id/`` symlink for a Logitech (vendor 046d)
         camera, which survives USB re-enumeration (video2 <-> video3).
      3. ``/dev/video2`` — documented fallback for this rig.
    """
    env_source = os.getenv("PLASTICSENSE_CAMERA_SOURCE")
    if env_source:
        return env_source
    if os.name == "nt":
        return "0"
    by_id_dir = Path("/dev/v4l/by-id")
    if by_id_dir.is_dir():
        candidates = sorted(by_id_dir.glob("usb-046d_*-video-index0"))
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
    return "/dev/video2"


DEFAULT_CAMERA_SOURCE = get_default_camera_source()

# Live-camera reliability settings (Phase E).
# ROI is a normalized (x1, y1, x2, y2) rectangle; None disables ROI filtering.
# It applies to live-camera mode only, never to explicit sample-image mode.
#
# ROLLBACK 2026-10-22: restored to the 2026-10-21 known-good defaults.  The
# platform guard / ROI / box-area filters added on 2026-10-22 rejected real
# items resting on the platform, so they are now opt-in.  Yesterday's captured
# backup (.backups/before-ir-integration-20261021-183651.tar.gz) had
# LIVE_CAMERA_ROI=None and LIVE_MIN_BOX_AREA=0.0 and no guard at all.
# Re-enable any of them without editing code:
#   PLASTICSENSE_LIVE_ROI="x1,y1,x2,y2"
#   PLASTICSENSE_LIVE_MIN_BOX_AREA=0.002
#   PLASTICSENSE_LIVE_MAX_BOX_AREA=0.50
#   PLASTICSENSE_LIVE_MIN_ROI_OVERLAP=0.60
#   PLASTICSENSE_LIVE_PLATFORM_GUARD=1
#   PLASTICSENSE_LIVE_DETECT_CANDIDATES=1
_DEFAULT_LIVE_ROI = None
LIVE_CAMERA_ROI: Optional[tuple] = _DEFAULT_LIVE_ROI
if os.getenv("PLASTICSENSE_LIVE_ROI"):
    _roi_values = tuple(float(v) for v in os.getenv("PLASTICSENSE_LIVE_ROI", "").split(","))
    if len(_roi_values) == 4 and 0.0 <= _roi_values[0] < _roi_values[2] <= 1.0 \
            and 0.0 <= _roi_values[1] < _roi_values[3] <= 1.0:
        LIVE_CAMERA_ROI = _roi_values
    else:
        logging.getLogger("plasticsense.config").warning(
            "Ignoring invalid PLASTICSENSE_LIVE_ROI=%r; using default %r.",
            os.getenv("PLASTICSENSE_LIVE_ROI"), _DEFAULT_LIVE_ROI,
        )
# Minimum/maximum normalized box area (w_norm * h_norm) accepted in live mode.
# 0.0 / 1.0 disable the gates (restored known-good behaviour).
LIVE_MIN_BOX_AREA = float(os.getenv("PLASTICSENSE_LIVE_MIN_BOX_AREA", "0.0"))
LIVE_MAX_BOX_AREA = float(os.getenv("PLASTICSENSE_LIVE_MAX_BOX_AREA", "1.0"))
# Fraction of the detection box that must lie inside the ROI. 0.0 disables it.
LIVE_MIN_ROI_OVERLAP = float(os.getenv("PLASTICSENSE_LIVE_MIN_ROI_OVERLAP", "0.0"))
# Platform guard: disabled by default (it did not exist in yesterday's working
# pipeline).  PLASTICSENSE_LIVE_PLATFORM_GUARD=1 re-enables it.
# PLASTICSENSE_LIVE_PLATFORM_MIN_BOX_COVERAGE tunes how much of the platform a
# box must swallow before it is rejected as the surface itself.
LIVE_PLATFORM_GUARD = os.getenv("PLASTICSENSE_LIVE_PLATFORM_GUARD", "0") == "1"
LIVE_PLATFORM_MIN_BOX_COVERAGE = float(
    os.getenv("PLASTICSENSE_LIVE_PLATFORM_MIN_BOX_COVERAGE", "0.75")
)
# Foreground (empty-platform baseline-difference) guard: opt-in.  A marginal
# detection whose box interior does not differ from the learned empty-platform
# baseline is rejected as background.  Requires PLASTICSENSE_LIVE_FOREGROUND_GUARD=1.
LIVE_FOREGROUND_GUARD = os.getenv("PLASTICSENSE_LIVE_FOREGROUND_GUARD", "0") == "1"
LIVE_FOREGROUND_MIN_BOX_FRACTION = float(
    os.getenv("PLASTICSENSE_LIVE_FOREGROUND_MIN_BOX_FRACTION", "0.04")
)
LIVE_FOREGROUND_STRONG_CONF = float(
    os.getenv("PLASTICSENSE_LIVE_FOREGROUND_STRONG_CONF", "0.60")
)
LIVE_FOREGROUND_PIXEL_DIFF = int(
    os.getenv("PLASTICSENSE_LIVE_FOREGROUND_PIXEL_DIFF", "25")
)
# UNKNOWN signal: opt-in (did not exist in yesterday's working pipeline).
LIVE_DETECT_CANDIDATES = os.getenv("PLASTICSENSE_LIVE_DETECT_CANDIDATES", "0") == "1"
LIVE_CANDIDATE_CONF = float(os.getenv("PLASTICSENSE_LIVE_CANDIDATE_CONF", "0.15"))
# Consecutive live frames a polymer must be detected before it is confirmed.
LIVE_CONFIRM_FRAMES = int(os.getenv("PLASTICSENSE_LIVE_CONFIRM_FRAMES", "3"))
# A live decision older than this is never used for an intake transaction.
LIVE_DECISION_MAX_AGE_S = float(os.getenv("PLASTICSENSE_LIVE_DECISION_MAX_AGE_S", "10.0"))
# An IR-staged detection awaiting operator confirmation expires after this
# long; a stale staged item must never authorise a transaction.
STAGED_ITEM_TTL_S = float(os.getenv("PLASTICSENSE_STAGED_ITEM_TTL_S", "60.0"))
# Per-frame debug logging is opt-in to avoid log spam.
DEBUG_LIVE = os.getenv("PLASTICSENSE_DEBUG_LIVE", "0") == "1"
# How often (in frames) the raw-prediction diagnostic is emitted while
# PLASTICSENSE_DEBUG_LIVE=1. 1 = every frame.
DEBUG_LIVE_EVERY_N_FRAMES = max(1, int(os.getenv("PLASTICSENSE_DEBUG_LIVE_EVERY_N", "1")))

# ESP32 actuator serial connection.
# PLASTICSENSE_ESP32_MODE: "serial" (default, physical ESP32) or "mock"
# (explicitly simulated actuation — used by automated tests).
ESP32_MODE = os.getenv("PLASTICSENSE_ESP32_MODE", "serial").strip().lower()
# Physical ESP32 USB serial port. The rig exposes the ESP32 on /dev/ttyUSB1;
# override with PLASTICSENSE_ESP32_PORT when the device enumerates elsewhere.
ESP32_SERIAL_PORT = os.getenv(
    "PLASTICSENSE_ESP32_PORT",
    "COM3" if os.name == "nt" else "/dev/ttyUSB1",
)
ESP32_BAUDRATE = int(os.getenv("PLASTICSENSE_ESP32_BAUDRATE", "115200"))

# Weight measurement (HX711 telemetry received over the ESP32 serial link).
# PLASTICSENSE_WEIGHT_MODE:
#   "auto"   (default) — serial telemetry when ESP32_MODE=serial,
#            explicitly simulated demo weight when ESP32_MODE=mock.
#   "serial" — always require real HX711 telemetry (unavailable otherwise).
#   "mock"   — explicitly enabled demo weight (never presented as real).
WEIGHT_MODE = os.getenv("PLASTICSENSE_WEIGHT_MODE", "auto").strip().lower()
# Firmware streams WEIGHT:<value> g at 1 Hz; older than this => stale.
WEIGHT_STALE_AFTER_S = float(os.getenv("PLASTICSENSE_WEIGHT_STALE_S", "5.0"))
# Documented near-zero noise band (grams): |reading| <= this is normalized to
# 0.0 g (an empty, tared platform). Readings significantly BELOW zero are
# never accepted as an item weight — they indicate an untared platform or a
# reversed/incorrect calibration factor.
WEIGHT_ZERO_TOLERANCE_G = float(os.getenv("PLASTICSENSE_WEIGHT_ZERO_TOL_G", "1.0"))
# Plausibility window for the HX711 in grams (tare noise floor .. full range).
WEIGHT_MIN_G = float(os.getenv("PLASTICSENSE_WEIGHT_MIN_G", "-5.0"))
WEIGHT_MAX_G = float(os.getenv("PLASTICSENSE_WEIGHT_MAX_G", "5000.0"))

# ------------------------------------------------------------
# Physical bin registry
# ------------------------------------------------------------
# The machine has exactly THREE physical bins. The bin id is the number sent
# to the ESP32 over serial ("ROUTE:<polymer>:<bin_id>:<category>"), so it is
# always a plain digit string — never a material-specific name.
BIN_CHEMICAL = "1"   # PVC / LDPE / PS  -> chemical / advanced feedstock
BIN_MECHANICAL = "2"  # PET / HDPE / PP  -> mechanical recycling
BIN_REJECTED = "3"   # unknown / unusable items -> manual sort

BIN_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    BIN_CHEMICAL: {
        "id": BIN_CHEMICAL,
        "label": "Chemical Recycling",
        "short_label": "CHEMICAL",
        "color": "#8B5CF6",
        "accepts": ("PVC", "LDPE", "PS"),
    },
    BIN_MECHANICAL: {
        "id": BIN_MECHANICAL,
        "label": "Mechanical Recycling",
        "short_label": "MECHANICAL",
        "color": "#10B981",
        "accepts": ("PET", "HDPE", "PP"),
    },
    BIN_REJECTED: {
        "id": BIN_REJECTED,
        "label": "Rejected / Manual Sort",
        "short_label": "REJECTED",
        "color": "#6B7280",
        "accepts": (),
    },
}

# Category string sent to the firmware for each bin.
BIN_CATEGORIES: Dict[str, str] = {
    BIN_CHEMICAL: "Chemical",
    BIN_MECHANICAL: "Mechanical",
    BIN_REJECTED: "Rejected",
}

# Legacy per-polymer bin ids (pre three-bin machine) mapped onto the current
# bins, so historical rows can be migrated in place.
LEGACY_BIN_ID_MAP: Dict[str, str] = {
    "BIN_1_PET": BIN_MECHANICAL,
    "BIN_2_HDPE": BIN_MECHANICAL,
    "BIN_5_PP": BIN_MECHANICAL,
    "BIN_3_PVC": BIN_CHEMICAL,
    "BIN_4_LDPE": BIN_CHEMICAL,
    "BIN_6_PS": BIN_CHEMICAL,
    "BIN_REJECT": BIN_REJECTED,
    "BIN_GENERAL": BIN_REJECTED,
    # Intermediate builds used the bare polymer name as bin id.
    "BIN_PET": BIN_MECHANICAL,
    "BIN_HDPE": BIN_MECHANICAL,
    "BIN_PP": BIN_MECHANICAL,
    "BIN_PVC": BIN_CHEMICAL,
    "BIN_LDPE": BIN_CHEMICAL,
    "BIN_PS": BIN_CHEMICAL,
}

# Points are awarded 1 point per 1 rupee of reward (₹1 => 1 point).
POINTS_PER_RUPEE = float(os.getenv("PLASTICSENSE_POINTS_PER_RUPEE", "1.0"))


# ---------------------------------------------------------------------------
# Customer Rewards Portal (prototype / demonstration configuration)
# ---------------------------------------------------------------------------
# Customer-facing points are deliberately separate from the machine's 1 point
# per rupee ledger. The prototype keeps the customer maths simple:
#   10 customer points = ₹1 of recycling reward
#   100 customer points = ₹10 demo voucher (100% prototype credit)
#
# The per-polymer table below is a clearly-labelled DEMO rate card. It mirrors
# the machine reward policy at 10 customer points per ₹1:
#   base_points = base_reward * 10, points_per_kg = rate_per_kg * 10
# If a polymer is missing from this table, the fallback awards
# CUSTOMER_POINTS_PER_RUPEE points for every verified rupee of reward. Adjust
# this table when a real incentive scheme is approved; it is not a market
# valuation and must not be presented as purchase credit.
CUSTOMER_POINTS_PER_RUPEE = float(
    os.getenv("PLASTICSENSE_CUSTOMER_POINTS_PER_RUPEE", "10.0")
)
CUSTOMER_PROTOTYPE_RATES: Dict[str, Dict[str, float]] = {
    "PET": {"base_points": 5.0, "points_per_kg": 250.0},
    "HDPE": {"base_points": 6.0, "points_per_kg": 280.0},
    "PVC": {"base_points": 2.0, "points_per_kg": 80.0},
    "LDPE": {"base_points": 3.0, "points_per_kg": 150.0},
    "PP": {"base_points": 4.5, "points_per_kg": 220.0},
    "PS": {"base_points": 2.5, "points_per_kg": 100.0},
}

# Identity of this physical machine. A customer QR session is scoped to it.
MACHINE_ID = os.getenv("PLASTICSENSE_MACHINE_ID", "PS-01")

# Session / QR lifetimes (seconds).
CUSTOMER_SESSION_TTL_S = int(os.getenv("PLASTICSENSE_CUSTOMER_SESSION_TTL_S", str(12 * 3600)))
MACHINE_QR_TTL_S = int(os.getenv("PLASTICSENSE_MACHINE_QR_TTL_S", str(10 * 60)))
MACHINE_CLAIM_TTL_S = int(os.getenv("PLASTICSENSE_MACHINE_CLAIM_TTL_S", str(5 * 60)))

# Demo voucher (never a real payment gateway).
REDEMPTION_THRESHOLD_POINTS = float(os.getenv("PLASTICSENSE_REDEMPTION_POINTS", "100.0"))
REDEMPTION_VALUE_RUPEES = float(os.getenv("PLASTICSENSE_REDEMPTION_VALUE", "10.0"))

# Cookie is HTTP-only and SameSite=Lax. Enable Secure only after HTTPS is set
# up on the LAN; the demo normally runs over plain HTTP.
CUSTOMER_COOKIE_NAME = "ps_customer_session"
CUSTOMER_COOKIE_SECURE = os.getenv("PLASTICSENSE_CUSTOMER_COOKIE_SECURE", "0") == "1"

# Seeded demo account credentials. The password is hashed before storage; the
# account is created only by the explicit `python -m plasticsense.portal.seed_demo`
# command (never by a hidden authentication bypass).
DEMO_CUSTOMER_PHONE = os.getenv("PLASTICSENSE_DEMO_PHONE", "9000000000")
DEMO_CUSTOMER_NAME = os.getenv("PLASTICSENSE_DEMO_NAME", "Demo Customer")
DEMO_CUSTOMER_PASSWORD = os.getenv("PLASTICSENSE_DEMO_PASSWORD", "demo1234")


def get_bin_label(bin_id: str) -> str:
    """Human-readable label for a bin id (falls back to the raw id)."""
    definition = BIN_DEFINITIONS.get(str(bin_id))
    return definition["label"] if definition else f"Bin {bin_id}"


# Polymer Recycling & Market Rates Configuration (₹ per kg)
POLYMER_MARKET_RATES: Dict[str, Dict[str, Any]] = {
    "PET": {
        "name": "Polyethylene Terephthalate",
        "resin_id": 1,
        "category": "Mechanical",
        "rate_per_kg": 25.00,  # ₹25/kg
        "base_reward": 0.50,   # Base ₹0.50 per item
        "hex_color": "#148CEB",
        "bin_id": "2",
        "process": "Mechanical Flaking & rPET Pellet Extrusion",
        "recyclable": True,
        "typical_weight_range": (20.0, 45.0),  # grams
    },
    "HDPE": {
        "name": "High-Density Polyethylene",
        "resin_id": 2,
        "category": "Mechanical",
        "rate_per_kg": 28.00,  # ₹28/kg
        "base_reward": 0.60,
        "hex_color": "#32CD32",
        "bin_id": "2",
        "process": "Mechanical Granulation & Blow-Molding Reuse",
        "recyclable": True,
        "typical_weight_range": (30.0, 65.0),
    },
    "PVC": {
        "name": "Polyvinyl Chloride",
        "resin_id": 3,
        "category": "Chemical",
        "rate_per_kg": 8.00,   # ₹8/kg
        "base_reward": 0.20,
        "hex_color": "#C832C8",
        "bin_id": "1",
        "process": "Chemical Dechlorination & Pyrolysis Recovery",
        "recyclable": False,  # Non-standard in curbside mechanical
        "typical_weight_range": (40.0, 90.0),
    },
    "LDPE": {
        "name": "Low-Density Polyethylene",
        "resin_id": 4,
        "category": "Chemical",
        "rate_per_kg": 15.00,  # ₹15/kg
        "base_reward": 0.30,
        "hex_color": "#FFD700",
        "bin_id": "1",
        "process": "Chemical Feedstock Pyrolysis to Hydrocarbon Oil",
        "recyclable": True,
        "typical_weight_range": (8.0, 25.0),
    },
    "PP": {
        "name": "Polypropylene",
        "resin_id": 5,
        "category": "Mechanical",
        "rate_per_kg": 22.00,  # ₹22/kg
        "base_reward": 0.45,
        "hex_color": "#FF8C00",
        "bin_id": "2",
        "process": "Mechanical Compounding for Automotive/Tub Applications",
        "recyclable": True,
        "typical_weight_range": (15.0, 50.0),
    },
    "PS": {
        "name": "Polystyrene",
        "resin_id": 6,
        "category": "Chemical",
        "rate_per_kg": 10.00,  # ₹10/kg
        "base_reward": 0.25,
        "hex_color": "#F05050",
        "bin_id": "1",
        "process": "Chemical Solvolysis & Monomer Depolymerization",
        "recyclable": False,
        "typical_weight_range": (10.0, 35.0),
    },
}
