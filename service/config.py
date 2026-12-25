"""Runtime configuration for the CV-2 tracking service."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_TMP_DIR = Path(os.getenv("TRACKER_DATA_DIR", str(ROOT_DIR / "tmp_jobs")))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT_DIR / "models" / "yolo11n.onnx")))

TRACKER_VERSION = "cv2-kalman-cmc-v1.0"
MAX_DURATION_SECONDS = float(os.getenv("MAX_DURATION_SECONDS", "20.0"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(200 * 1024 * 1024)))  # 200 MB
MAX_FRAME_WIDTH = int(os.getenv("MAX_FRAME_WIDTH", "1280"))

ALLOWED_EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"}
DETECTOR_INPUT_SIZE = int(os.getenv("DETECTOR_INPUT_SIZE", "640"))
DETECTOR_CONF_THRESHOLD = float(os.getenv("DETECTOR_CONF_THRESHOLD", "0.35"))
DETECTOR_NMS_IOU = float(os.getenv("DETECTOR_NMS_IOU", "0.45"))

# Default tracker settings (updated once eval/frozen_cmc.json is locked in).
TRACKER_CONFIG_PATH = Path(
    os.getenv("TRACKER_CONFIG_PATH", str(ROOT_DIR / "eval" / "frozen_cmc.json"))
)
ENABLE_CMC = os.getenv("ENABLE_CMC", "true").lower() not in ("0", "false", "no")
