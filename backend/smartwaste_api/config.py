"""Configuration for the SmartWaste AI inference API."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"

CLASS_NAMES: list[str] = [
    "plastic_bottle",
    "plastic_bag_wrapper",
    "can",
    "paper_carton",
    "glass",
    "plastic_cup_container",
]

DEFAULT_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"


def get_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:3000"]


def get_model_path() -> Path | None:
    explicit = os.getenv("MODEL_PATH", "").strip()
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        return candidate if candidate.is_file() else None

    for filename in ("best.onnx", "best.pt"):
        candidate = MODELS_DIR / filename
        if candidate.is_file():
            return candidate
    return None


MAX_FILE_MB: int = int(os.getenv("MAX_FILE_MB", "10"))
MAX_FILE_BYTES: int = MAX_FILE_MB * 1024 * 1024
INPUT_SIZE: int = int(os.getenv("INPUT_SIZE", "640"))
MAX_CONCURRENT_INFERENCES: int = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCES", "2")))
RATE_LIMIT_PER_MIN: int = max(1, int(os.getenv("RATE_LIMIT_PER_MIN", "30")))
ALLOW_PRETRAINED_FALLBACK: bool = os.getenv("ALLOW_PRETRAINED_FALLBACK", "true").lower() in {
    "1",
    "true",
    "yes",
}
MODEL_DISPLAY_NAME: str = os.getenv("MODEL_NAME", "yolov8n-smartwaste")
