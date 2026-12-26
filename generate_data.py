"""Generate a clearly labeled SYNTHETIC teen mental health screening dataset.

NOTE: This script is ONLY used because no real dataset was attached.
All records generated here are synthetic demo records designed with realistic,
domain-inspired correlations and realistic noise — never claim this is clinical data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_DIR, DATASET_PATH, FEATURE_COLUMNS, SAMPLE_CSV_PATH, TARGET_COLUMN


def generate_synthetic_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset with 11 features and target 'risk_level'."""
    rng = np.random.default_rng(seed)

    age = rng.integers(12, 20, size=n_samples)

    stress_level = rng.choice(["Low", "Medium", "High"], size=n_samples, p=[0.30, 0.38, 0.32])
    social_interaction = rng.choice(["Low", "Medium", "High"], size=n_samples, p=[0.28, 0.40, 0.32])
    parental_support = rng.choice(["Low", "Medium", "High"], size=n_samples, p=[0.25, 0.40, 0.35])

    hungry_sleep = rng.choice(["Yes", "No"], size=n_samples, p=[0.18, 0.82])
    orphan_status = rng.choice(["Yes", "No"], size=n_samples, p=[0.10, 0.90])
    physical_activity = rng.choice(["Yes", "No"], size=n_samples, p=[0.52, 0.48])
    eating_habits = rng.choice(["Healthy", "Unhealthy"], size=n_samples, p=[0.50, 0.50])

    # Sleep duration influenced softly by stress and screen time
    base_screen = rng.normal(loc=4.8, scale=2.1, size=n_samples)
    stress_screen_boost = np.where(stress_level == "High", 1.1, np.where(stress_level == "Medium", 0.3, -0.5))
    screen_time = np.clip(np.round(base_screen + stress_screen_boost, 1), 0.5, 14.0)

    base_sleep = rng.normal(loc=7.4, scale=1.4, size=n_samples)
    stress_sleep_drop = np.where(stress_level == "High", -1.1, np.where(stress_level == "Medium", -0.3, 0.5))
    screen_sleep_drop = -0.14 * np.maximum(screen_time - 4.0, 0.0)
    sleep_duration = np.clip(np.round(base_sleep + stress_sleep_drop + screen_sleep_drop, 1), 3.0, 11.5)

    # Sleep quality correlated with sleep_duration, stress, and hungry_sleep
    sleep_quality_list: list[str] = []
    for i in range(n_samples):
        q_score = (
            (sleep_duration[i] - 6.8) * 0.75
            + (1.0 if stress_level[i] == "Low" else (0.0 if stress_level[i] == "Medium" else -1.0))
            + (-0.7 if hungry_sleep[i] == "Yes" else 0.2)
            + (0.4 if physical_activity[i] == "Yes" else -0.2)
            + rng.normal(0.0, 0.7)
        )
        if q_score >= 0.75:
            sleep_quality_list.append("Good")
        elif q_score <= -0.55:
            sleep_quality_list.append("Poor")
        else:
            sleep_quality_list.append("Average")
    sleep_quality = np.array(sleep_quality_list)

    # Compute latent risk score with realistic overlap/noise so models do NOT get fake 100% accuracy
    risk_score = np.zeros(n_samples, dtype=float)
    risk_score += np.where(stress_level == "High", 2.3, np.where(stress_level == "Medium", 1.0, -0.8))
    risk_score += np.where(social_interaction == "Low", 1.4, np.where(social_interaction == "Medium", 0.3, -0.8))
    risk_score += np.where(parental_support == "Low", 1.6, np.where(parental_support == "Medium", 0.3, -0.9))
    risk_score += np.where(hungry_sleep == "Yes", 1.4, -0.2)
    risk_score += np.where(orphan_status == "Yes", 1.3, 0.0)
    risk_score += np.where(physical_activity == "No", 0.85, -0.65)
    risk_score += np.where(eating_habits == "Unhealthy", 0.8, -0.55)
    risk_score += np.where(sleep_quality == "Poor", 1.35, np.where(sleep_quality == "Average", 0.2, -0.75))
    risk_score += np.where(sleep_duration < 5.5, 1.35, np.where(sleep_duration < 6.8, 0.5, -0.45))
    risk_score += np.where(screen_time > 8.0, 1.15, np.where(screen_time > 5.5, 0.4, -0.35))
    risk_score += np.where((age >= 16) & (age <= 18), 0.25, 0.0)

    # Add realistic human variability / unmeasured factors
    risk_score += rng.normal(loc=0.0, scale=1.35, size=n_samples)

    # Assign balanced-ish Low / Medium / High tertiles via fixed quantiles
    q_low, q_high = np.quantile(risk_score, [0.34, 0.68])
    risk_level = np.where(risk_score <= q_low, "Low", np.where(risk_score <= q_high, "Medium", "High"))

    df = pd.DataFrame(
        {
            "age": age,
            "sleep_duration": sleep_duration,
            "screen_time": screen_time,
            "stress_level": stress_level,
            "social_interaction": social_interaction,
            "parental_support": parental_support,
            "hungry_sleep": hungry_sleep,
            "orphan_status": orphan_status,
            "physical_activity": physical_activity,
            "eating_habits": eating_habits,
            "sleep_quality": sleep_quality,
            TARGET_COLUMN: risk_level,
        }
    )

    # Introduce a tiny realistic number of missing/dirty cells in training CSV
    # so the cleaning step in train_models.py genuinely cleans real defects.
    missing_idx_sleep = rng.choice(n_samples, size=10, replace=False)
    missing_idx_eating = rng.choice(n_samples, size=8, replace=False)
    df.loc[missing_idx_sleep, "sleep_duration"] = np.nan
    df.loc[missing_idx_eating, "eating_habits"] = np.nan

    # Add 5 duplicate rows for deduplication demonstration in train_models.py
    dups = df.sample(n=5, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    return df


def create_sample_upload_csv() -> pd.DataFrame:
    """Create a clean 10-row sample CSV (features only) for testing web app CSV upload."""
    rows = [
        [14, 8.5, 2.5, "Low", "High", "High", "No", "No", "Yes", "Healthy", "Good"],
        [16, 6.2, 6.0, "Medium", "Medium", "Medium", "No", "No", "Yes", "Healthy", "Average"],
        [17, 4.5, 9.5, "High", "Low", "Low", "Yes", "No", "No", "Unhealthy", "Poor"],
        [15, 7.8, 3.2, "Low", "High", "High", "No", "No", "Yes", "Healthy", "Good"],
        [18, 5.0, 8.8, "High", "Low", "Low", "Yes", "Yes", "No", "Unhealthy", "Poor"],
        [13, 8.0, 4.0, "Medium", "High", "High", "No", "No", "Yes", "Unhealthy", "Average"],
        [19, 5.8, 7.5, "High", "Medium", "Low", "No", "No", "No", "Unhealthy", "Poor"],
        [16, 7.2, 4.8, "Medium", "Medium", "High", "No", "No", "Yes", "Healthy", "Average"],
        [14, 4.8, 10.2, "High", "Low", "Medium", "Yes", "No", "No", "Unhealthy", "Poor"],
        [15, 8.8, 2.0, "Low", "High", "High", "No", "No", "Yes", "Healthy", "Good"],
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(n_samples=1200, seed=42)
    df.to_csv(DATASET_PATH, index=False)

    sample_df = create_sample_upload_csv()
    sample_df.to_csv(SAMPLE_CSV_PATH, index=False)

    print(f"[MindGuard] Saved SYNTHETIC dataset: {DATASET_PATH} ({len(df)} rows)")
    print("[MindGuard] Raw class distribution:")
    print(df[TARGET_COLUMN].value_counts().to_string())
    print(f"[MindGuard] Saved sample upload CSV: {SAMPLE_CSV_PATH} ({len(sample_df)} rows)")


if __name__ == "__main__":
    main()
