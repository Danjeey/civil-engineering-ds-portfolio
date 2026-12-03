"""Shared paths, constants, RDD2022 class taxonomy, and hardware-safe defaults."""

from __future__ import annotations

from pathlib import Path

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
YOLO_DATASET_DIR = PROCESSED_DIR / "yolo_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RUNS_DIR = PROJECT_ROOT / "runs"

HF_DATASET_REPO = "dronefreak/RDD2022"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main"

CLASS_NAMES: tuple[str, ...] = (
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole",
)

CLASS_CODES: dict[int, str] = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40",
}

CLASS_DISPLAY_NAMES: dict[int, str] = {
    0: "D00 - Longitudinal Crack",
    1: "D10 - Transverse Crack",
    2: "D20 - Alligator Crack",
    3: "D40 - Pothole",
}

CODE_TO_CLASS_ID: dict[str, int] = {code: idx for idx, code in CLASS_CODES.items()}
NAME_TO_CLASS_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Subset countries selected for consistent road-perspective square imagery (~512-720 px).
# Norway (~3650x2044 stitched survey frames, 0 potholes) is excluded from the 640px subset
# and documented explicitly in reports/data_audit.json and README.md.
DEFAULT_SUBSET_COUNTRIES: tuple[str, ...] = (
    "Japan",
    "India",
    "United_States",
    "Czech",
    "China_MotorBike",
    "China_Drone",
)

# Hardware-safe defaults for Windows 4 GB VRAM GPU (e.g., RTX 3050 Ti Laptop GPU).
DEFAULT_IMGSZ = 640
DEFAULT_WORKERS = 2
DEFAULT_BATCH_BY_MODEL: dict[str, int] = {
    "yolov8n.pt": 8,
    "yolov8s.pt": 4,
    "yolo11n.pt": 8,
    "yolo26n.pt": 8,
}
