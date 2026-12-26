"""Application configuration and shared feature definitions for MindGuard."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
INSTANCE_DIR = BASE_DIR / "instance"

DATABASE_PATH = Path(os.environ.get("MINDGUARD_DB_PATH", INSTANCE_DIR / "mindguard.db"))
SECRET_KEY_PATH = INSTANCE_DIR / ".secret_key"

DATASET_PATH = DATA_DIR / "mindguard_synthetic_dataset.csv"
SAMPLE_CSV_PATH = DATA_DIR / "sample_upload.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"
PREPROCESSING_PATH = MODELS_DIR / "preprocessing.joblib"

RISK_LABELS = ["Low", "Medium", "High"]

NUMERIC_FEATURES = ["age", "sleep_duration", "screen_time"]
CATEGORICAL_FEATURES = [
    "stress_level",
    "social_interaction",
    "parental_support",
    "hungry_sleep",
    "orphan_status",
    "physical_activity",
    "eating_habits",
    "sleep_quality",
]

FEATURE_COLUMNS = [
    "age",
    "sleep_duration",
    "screen_time",
    "stress_level",
    "social_interaction",
    "parental_support",
    "hungry_sleep",
    "orphan_status",
    "physical_activity",
    "eating_habits",
    "sleep_quality",
]

TARGET_COLUMN = "risk_level"

# Explicit, human-meaningful ordinal encoding maps for ML preprocessing
ORDINAL_MAPS = {
    "stress_level": {"Low": 0, "Medium": 1, "High": 2},
    "social_interaction": {"Low": 0, "Medium": 1, "High": 2},
    "parental_support": {"Low": 0, "Medium": 1, "High": 2},
    "hungry_sleep": {"No": 0, "Yes": 1},
    "orphan_status": {"No": 0, "Yes": 1},
    "physical_activity": {"No": 0, "Yes": 1},
    "eating_habits": {"Unhealthy": 0, "Healthy": 1},
    "sleep_quality": {"Poor": 0, "Average": 1, "Good": 2},
}

ALLOWED_VALUES = {
    col: list(mapping.keys()) for col, mapping in ORDINAL_MAPS.items()
}

# Numeric validation bounds
NUMERIC_BOUNDS = {
    "age": {"min": 12, "max": 19, "integer": True, "unit": "years"},
    "sleep_duration": {"min": 0.5, "max": 16.0, "integer": False, "unit": "hours/night"},
    "screen_time": {"min": 0.0, "max": 20.0, "integer": False, "unit": "hours/day"},
}

MODEL_REGISTRY = [
    {"key": "random_forest", "name": "Random Forest", "filename": "random_forest.joblib", "uses_scaling": False},
    {"key": "svm", "name": "SVM", "filename": "svm.joblib", "uses_scaling": True},
    {"key": "decision_tree", "name": "Decision Tree", "filename": "decision_tree.joblib", "uses_scaling": False},
    {"key": "xgboost", "name": "XGBoost", "filename": "xgboost.joblib", "uses_scaling": False},
    {"key": "lightgbm", "name": "LightGBM", "filename": "lightgbm.joblib", "uses_scaling": False},
    {"key": "catboost", "name": "CatBoost", "filename": "catboost.joblib", "uses_scaling": False},
]


def load_or_create_secret_key() -> str:
    """Load SECRET_KEY from environment or persist a secure local key."""
    env_key = os.environ.get("MINDGUARD_SECRET_KEY")
    if env_key:
        return env_key

    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    if SECRET_KEY_PATH.exists():
        stored = SECRET_KEY_PATH.read_text(encoding="utf-8").strip()
        if stored:
            return stored

    generated = secrets.token_hex(32)
    SECRET_KEY_PATH.write_text(generated, encoding="utf-8")
    try:
        os.chmod(SECRET_KEY_PATH, 0o600)
    except OSError:
        # Windows filesystems may ignore POSIX chmod flags.
        pass
    return generated


class Config:
    """Flask configuration class."""

    SECRET_KEY = load_or_create_secret_key()
    DATABASE_PATH = str(DATABASE_PATH)
    MAX_CONTENT_LENGTH = 2 * 1024 * 1024  # 2 MB upload limit
    MAX_CSV_ROWS = 500
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("MINDGUARD_COOKIE_SECURE", "0") == "1"
    WTF_CSRF_TIME_LIMIT = 3600  # 1 hour
    WTF_CSRF_HEADERS = ["X-CSRFToken", "X-CSRF-Token"]
