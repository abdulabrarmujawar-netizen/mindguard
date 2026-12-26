"""End-to-end ML training pipeline for MindGuard.

Steps:
1. Load dataset (generates synthetic dataset automatically if missing).
2. Clean data (strip whitespace, drop duplicates, impute missing values).
3. Encode categorical columns using explicit ordinal/binary mappings.
4. Stratified 80% train / 20% test split.
5. Scale numeric features where needed (StandardScaler pipeline for SVM only).
6. Train 6 models separately: Random Forest, SVM, Decision Tree, XGBoost, LightGBM, CatBoost.
7. Evaluate on the held-out 20% test set with REAL metrics (never hardcoded).
8. Save models + preprocessing metadata + real metrics.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODELS_DIR,
    MODEL_REGISTRY,
    NUMERIC_FEATURES,
    ORDINAL_MAPS,
    PREPROCESSING_PATH,
    RISK_LABELS,
    TARGET_COLUMN,
)
from generate_data import main as generate_synthetic_main


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean missing values, whitespace, casing, and duplicate rows."""
    raw_rows = len(df)
    cleaned = df.copy()

    # Normalize column headers
    cleaned.columns = [c.strip() for c in cleaned.columns]

    # Verify required columns exist
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [c for c in required if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    cleaned = cleaned[required]

    # Remove duplicates
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = raw_rows - len(cleaned)

    # Track and clean missing values
    missing_filled = 0
    for col in NUMERIC_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        n_miss = int(cleaned[col].isna().sum())
        if n_miss:
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)
            missing_filled += n_miss

    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        # Normalize capitalization to match canonical labels
        canonical_map = (
            {k.lower(): k for k in RISK_LABELS}
            if col == TARGET_COLUMN
            else {k.lower(): k for k in ORDINAL_MAPS[col].keys()}
        )
        cleaned[col] = cleaned[col].str.lower().map(canonical_map)
        n_miss = int(cleaned[col].isna().sum())
        if n_miss:
            mode_val = str(cleaned[col].mode(dropna=True).iloc[0])
            cleaned[col] = cleaned[col].fillna(mode_val)
            missing_filled += n_miss

    report = {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(cleaned)),
        "duplicates_removed": int(duplicates_removed),
        "missing_values_imputed": int(missing_filled),
    }
    return cleaned, report


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the 11 features into numeric matrix with explicit meaningful ordering."""
    X = pd.DataFrame(index=df.index)
    for col in FEATURE_COLUMNS:
        if col in NUMERIC_FEATURES:
            X[col] = df[col].astype(float)
        else:
            mapped = df[col].map(ORDINAL_MAPS[col])
            if mapped.isna().any():
                raise ValueError(f"Unexpected category value in column '{col}'.")
            X[col] = mapped.astype(int)
    return X


def build_models() -> dict[str, object]:
    """Instantiate the 6 required classification models."""
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "svm": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(kernel="rbf", C=1.5, gamma="scale", random_state=42),
                        cv=5,
                    ),
                ),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=42,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.07,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.07,
            loss_function="MultiClass",
            random_seed=42,
            verbose=0,
        ),
    }


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute real evaluation metrics on the held-out test split."""
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=RISK_LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": cm,
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in RISK_LABELS
        },
    }


def train_all(dataset_path: Path = DATASET_PATH, is_synthetic: bool = True) -> dict[str, object]:
    """Run the full training, evaluation, and artifact-saving pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        print("[MindGuard] No dataset found. Generating synthetic demo dataset...")
        generate_synthetic_main()
        is_synthetic = True

    print(f"[MindGuard] Loading dataset from {dataset_path}")
    raw_df = pd.read_csv(dataset_path)
    clean_df, clean_report = clean_dataset(raw_df)
    print(f"[MindGuard] Cleaning summary: {clean_report}")

    label_to_id = {label: idx for idx, label in enumerate(RISK_LABELS)}
    X = encode_features(clean_df)
    y = clean_df[TARGET_COLUMN].map(label_to_id).astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    class_distribution = {
        label: int((clean_df[TARGET_COLUMN] == label).sum()) for label in RISK_LABELS
    }
    train_distribution = {label: int((y_train == idx).sum()) for idx, label in enumerate(RISK_LABELS)}
    test_distribution = {label: int((y_test == idx).sum()) for idx, label in enumerate(RISK_LABELS)}

    preprocessing_meta = {
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "ordinal_maps": ORDINAL_MAPS,
        "risk_labels": RISK_LABELS,
        "label_to_id": label_to_id,
        "scaling_note": "StandardScaler is fitted inside the SVM pipeline only; tree-based models use unscaled encoded features.",
    }
    joblib.dump(preprocessing_meta, PREPROCESSING_PATH)

    models = build_models()
    model_results: list[dict[str, object]] = []

    print(f"[MindGuard] Training 6 models on {len(X_train)} train / {len(X_test)} test rows...")
    for entry in MODEL_REGISTRY:
        key = entry["key"]
        name = entry["name"]
        model = models[key]

        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test)).ravel().astype(int)

        metrics = evaluate_model(y_test, y_pred)
        artifact_path = MODELS_DIR / entry["filename"]
        joblib.dump(model, artifact_path)

        model_record = {
            "key": key,
            "name": name,
            "filename": entry["filename"],
            "uses_scaling": entry["uses_scaling"],
            **metrics,
        }
        model_results.append(model_record)

        print(
            f"  - {name:14s} | Acc: {metrics['accuracy']*100:5.2f}% | "
            f"Prec(W): {metrics['precision_weighted']*100:5.2f}% | "
            f"Rec(W): {metrics['recall_weighted']*100:5.2f}% | "
            f"F1(W): {metrics['f1_weighted']*100:5.2f}%"
        )

    payload = {
        "project": "MindGuard",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset": {
            "filename": dataset_path.name,
            "is_synthetic": is_synthetic,
            "source_label": (
                "SYNTHETIC DEMO DATASET (No real dataset attached)"
                if is_synthetic
                else f"Provided dataset: {dataset_path.name}"
            ),
            **clean_report,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "split_ratio": "80% train / 20% test (stratified, random_state=42)",
            "class_distribution": class_distribution,
            "train_distribution": train_distribution,
            "test_distribution": test_distribution,
        },
        "risk_labels": RISK_LABELS,
        "feature_columns": FEATURE_COLUMNS,
        "models": model_results,
    }

    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[MindGuard] Saved real evaluation metrics to {METRICS_PATH}")
    return payload


if __name__ == "__main__":
    custom_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATASET_PATH
    synthetic_flag = custom_path.resolve() == DATASET_PATH.resolve()
    train_all(dataset_path=custom_path, is_synthetic=synthetic_flag)
