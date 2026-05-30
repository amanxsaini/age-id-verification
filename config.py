import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
TEMP_FOLDER = BASE_DIR / "temp"

MIN_AGE = int(os.getenv("MIN_AGE", "18"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "pdf"}
ALLOWED_VIDEO_EXTENSIONS = {"webm", "mp4"}

# OpenCV quality thresholds (Laplacian variance — higher = sharper)
MIN_BLUR_SCORE = float(os.getenv("MIN_BLUR_SCORE", "80"))
MIN_BRIGHTNESS = float(os.getenv("MIN_BRIGHTNESS", "40"))
MAX_BRIGHTNESS = float(os.getenv("MAX_BRIGHTNESS", "220"))

# EasyOCR languages (comma-separated in .env, e.g. "en,hi")
EASYOCR_LANGUAGES = [
    lang.strip()
    for lang in os.getenv("EASYOCR_LANGUAGES", "en,hi").split(",")
    if lang.strip()
]
EASYOCR_GPU = os.getenv("EASYOCR_GPU", "false").lower() in ("1", "true", "yes")

FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
SECRET_KEY = os.getenv("SECRET_KEY", "dev-change-me")

# MediaPipe liveness (Eye Aspect Ratio)
EAR_BLINK_THRESHOLD = float(os.getenv("EAR_BLINK_THRESHOLD", "0.21"))
EAR_CLOSED_FRAMES = int(os.getenv("EAR_CLOSED_FRAMES", "2"))
MIN_BLINKS_REQUIRED = int(os.getenv("MIN_BLINKS_REQUIRED", "1"))

# Face geometry match: mean landmark distance (0–1 scale; lower = better match)
MAX_FACE_MATCH_DISTANCE = float(os.getenv("MAX_FACE_MATCH_DISTANCE", "0.42"))
ID_FACE_DETECTION_CONFIDENCE = float(os.getenv("ID_FACE_DETECTION_CONFIDENCE", "0.3"))

# Frontend liveness capture (seconds)
LIVENESS_COUNTDOWN_SECONDS = int(os.getenv("LIVENESS_COUNTDOWN_SECONDS", "3"))
LIVENESS_RECORD_SECONDS = int(os.getenv("LIVENESS_RECORD_SECONDS", "4"))

# Optional SQLite verification log (Step 5 stretch)
VERIFICATION_LOG_DB = BASE_DIR / "data" / "verifications.db"
ENABLE_VERIFICATION_LOG = os.getenv("ENABLE_VERIFICATION_LOG", "true").lower() in (
    "1",
    "true",
    "yes",
)
