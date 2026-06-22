import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project root  (AI-Phishing-URL-Detection/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
API_PORT    = int(os.getenv("API_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Model artifacts  (live in backend/)
# ---------------------------------------------------------------------------
_BACKEND_DIR = Path(__file__).resolve().parent

MODEL_PATH      = PROJECT_ROOT / Path(os.getenv("MODEL_PATH",      "backend/model.pkl"))
SCALER_PATH     = PROJECT_ROOT / Path(os.getenv("SCALER_PATH",     "backend/scaler.pkl"))
EVALUATION_PATH = PROJECT_ROOT / Path(os.getenv("EVALUATION_PATH", "backend/evaluation.json"))

# ---------------------------------------------------------------------------
# Dataset paths  (live in dataset/)
# FIX 2: Updated default XML path from phishing_dataset_20000.xml
#         to phishing_dataset_v2.xml to match the new dataset file.
# ---------------------------------------------------------------------------
DATASET_XML_PATH = PROJECT_ROOT / Path(os.getenv(
    "DATASET_XML_PATH",
    "dataset/phishing_dataset_v2.xml",   # FIXED: was phishing_dataset_20000.xml
))
DATASET_CSV_PATH = PROJECT_ROOT / Path(os.getenv(
    "DATASET_CSV_PATH",
    "dataset/converted_phishing.csv",
))

# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------
FRONTEND_INDEX_PATH = PROJECT_ROOT / Path(os.getenv(
    "FRONTEND_INDEX_PATH",
    "frontend/index.html",
))

# ---------------------------------------------------------------------------
# Startup diagnostics — printed once when the module is first imported
# ---------------------------------------------------------------------------
def _check_paths():
    checks = {
        "model.pkl":       MODEL_PATH,
        "scaler.pkl":      SCALER_PATH,
        "evaluation.json": EVALUATION_PATH,
        "frontend":        FRONTEND_INDEX_PATH,
        "dataset":         DATASET_XML_PATH,
    }
    missing = [name for name, path in checks.items() if not path.exists()]
    if missing:
        import logging
        logging.getLogger(__name__).warning(
            "Config: the following expected files are missing: %s",
            ", ".join(missing),
        )

_check_paths()