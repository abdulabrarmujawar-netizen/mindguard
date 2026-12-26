"""Model loading and separate (non-combined) inference service for MindGuard."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODELS_DIR,
    MODEL_REGISTRY,
    NUMERIC_FEATURES,
    PREPROCESSING_PATH,
    RISK_LABELS,
)


class ModelService:
    """Loads all 6 trained models and runs each one independently."""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.preprocessing: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self._loaded = False

    def load(self) -> None:
        """Load saved models, preprocessing config, and real evaluation metrics."""
        if not PREPROCESSING_PATH.exists():
            raise FileNotFoundError(
                f"Preprocessing metadata not found at {PREPROCESSING_PATH}. "
                "Please run 'python train_models.py' first."
            )

        self.preprocessing = joblib.load(PREPROCESSING_PATH)
        loaded_models: dict[str, Any] = {}

        for entry in MODEL_REGISTRY:
            path = MODELS_DIR / entry["filename"]
            if not path.exists():
                raise FileNotFoundError(
                    f"Trained model file missing: {path}. Please run 'python train_models.py' first."
                )
            loaded_models[entry["key"]] = joblib.load(path)

        self.models = loaded_models

        if METRICS_PATH.exists():
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        else:
            self.metrics = {}

        self._loaded = True

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def _encode_single(self, cleaned_input: dict[str, Any]) -> pd.DataFrame:
        ordinal_maps = self.preprocessing["ordinal_maps"]
        row: dict[str, float | int] = {}
        for col in FEATURE_COLUMNS:
            if col in NUMERIC_FEATURES:
                row[col] = float(cleaned_input[col])
            else:
                row[col] = int(ordinal_maps[col][cleaned_input[col]])
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    def predict_all_separately(self, cleaned_input: dict[str, Any]) -> list[dict[str, Any]]:
        """Run each of the 6 models separately and return individual predictions + confidence.

        Models are NEVER combined, averaged, or majority-voted.
        """
        self.ensure_loaded()
        X_row = self._encode_single(cleaned_input)
        labels = self.preprocessing.get("risk_labels", RISK_LABELS)

        results: list[dict[str, Any]] = []
        for entry in MODEL_REGISTRY:
            key = entry["key"]
            model = self.models[key]

            probs_raw = np.asarray(model.predict_proba(X_row))[0]
            # Normalize defensively in case of floating-point drift
            total = float(probs_raw.sum())
            if total > 0:
                probs_norm = probs_raw / total
            else:
                probs_norm = probs_raw

            pred_idx = int(np.argmax(probs_norm))
            pred_label = labels[pred_idx]
            confidence = float(probs_norm[pred_idx])

            prob_dict = {
                labels[i]: round(float(probs_norm[i]), 4)
                for i in range(len(labels))
            }

            results.append(
                {
                    "model_key": key,
                    "model_name": entry["name"],
                    "uses_scaling": entry["uses_scaling"],
                    "predicted_label": pred_label,
                    "confidence": round(confidence, 4),
                    "probabilities": prob_dict,
                }
            )
        return results

    def get_metrics(self) -> dict[str, Any]:
        """Return the real metrics loaded from models/metrics.json."""
        self.ensure_loaded()
        return self.metrics


model_service = ModelService()
