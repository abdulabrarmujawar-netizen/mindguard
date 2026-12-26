"""SQLite database initialization and parameterized data-access helpers."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import current_app, g


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS upload_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    valid_rows INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    batch_id INTEGER,
    source_type TEXT NOT NULL CHECK (source_type IN ('individual', 'csv')),
    row_number INTEGER,
    age INTEGER NOT NULL,
    sleep_duration REAL NOT NULL,
    screen_time REAL NOT NULL,
    stress_level TEXT NOT NULL CHECK (stress_level IN ('Low', 'Medium', 'High')),
    social_interaction TEXT NOT NULL CHECK (social_interaction IN ('Low', 'Medium', 'High')),
    parental_support TEXT NOT NULL CHECK (parental_support IN ('Low', 'Medium', 'High')),
    hungry_sleep TEXT NOT NULL CHECK (hungry_sleep IN ('Yes', 'No')),
    orphan_status TEXT NOT NULL CHECK (orphan_status IN ('Yes', 'No')),
    physical_activity TEXT NOT NULL CHECK (physical_activity IN ('Yes', 'No')),
    eating_habits TEXT NOT NULL CHECK (eating_habits IN ('Healthy', 'Unhealthy')),
    sleep_quality TEXT NOT NULL CHECK (sleep_quality IN ('Poor', 'Average', 'Good')),
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (batch_id) REFERENCES upload_batches (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL,
    model_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('Low', 'Medium', 'High')),
    confidence REAL NOT NULL,
    prob_low REAL NOT NULL,
    prob_medium REAL NOT NULL,
    prob_high REAL NOT NULL,
    FOREIGN KEY (assessment_id) REFERENCES assessments (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_assessments_user_created
    ON assessments (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_assessments_batch
    ON assessments (batch_id);

CREATE INDEX IF NOT EXISTS idx_model_predictions_assessment
    ON model_predictions (assessment_id);

CREATE INDEX IF NOT EXISTS idx_batches_user_created
    ON upload_batches (user_id, created_at DESC);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_db() -> sqlite3.Connection:
    """Get a per-request SQLite connection with foreign keys enabled."""
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE_PATH"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def close_db(_exc: BaseException | None = None) -> None:
    """Close the per-request SQLite connection if open."""
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db() -> None:
    """Create tables and indexes if they do not already exist."""
    db = get_db()
    db.executescript(SCHEMA_SQL)
    db.commit()


def create_user(full_name: str, email: str, password_hash: str) -> int:
    """Insert a new user with parameterized query and return user ID."""
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO users (full_name, email, password_hash, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (full_name.strip(), email.strip().lower(), password_hash, utc_now_iso()),
    )
    db.commit()
    return int(cursor.lastrowid)


def get_user_by_email(email: str) -> sqlite3.Row | None:
    """Fetch a user row by normalized email."""
    db = get_db()
    return db.execute(
        "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = ?",
        (email.strip().lower(),),
    ).fetchone()


def get_user_by_id(user_id: int) -> sqlite3.Row | None:
    """Fetch a user row without password hash by ID."""
    db = get_db()
    return db.execute(
        "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()


def create_upload_batch(user_id: int, filename: str, total_rows: int, valid_rows: int) -> int:
    """Record a CSV upload batch for a user."""
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO upload_batches (user_id, filename, total_rows, valid_rows, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (user_id, filename, total_rows, valid_rows, utc_now_iso()),
    )
    db.commit()
    return int(cursor.lastrowid)


def save_assessment_with_predictions(
    user_id: int,
    cleaned_input: dict[str, Any],
    predictions: list[dict[str, Any]],
    source_type: str = "individual",
    batch_id: int | None = None,
    row_number: int | None = None,
) -> int:
    """Persist an assessment and all 6 individual model predictions atomically."""
    db = get_db()
    created_at = utc_now_iso()
    cursor = db.execute(
        """
        INSERT INTO assessments (
            user_id, batch_id, source_type, row_number,
            age, sleep_duration, screen_time,
            stress_level, social_interaction, parental_support,
            hungry_sleep, orphan_status, physical_activity,
            eating_habits, sleep_quality, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            batch_id,
            source_type,
            row_number,
            int(cleaned_input["age"]),
            float(cleaned_input["sleep_duration"]),
            float(cleaned_input["screen_time"]),
            cleaned_input["stress_level"],
            cleaned_input["social_interaction"],
            cleaned_input["parental_support"],
            cleaned_input["hungry_sleep"],
            cleaned_input["orphan_status"],
            cleaned_input["physical_activity"],
            cleaned_input["eating_habits"],
            cleaned_input["sleep_quality"],
            created_at,
        ),
    )
    assessment_id = int(cursor.lastrowid)

    db.executemany(
        """
        INSERT INTO model_predictions (
            assessment_id, model_key, model_name, predicted_label,
            confidence, prob_low, prob_medium, prob_high
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                assessment_id,
                pred["model_key"],
                pred["model_name"],
                pred["predicted_label"],
                float(pred["confidence"]),
                float(pred["probabilities"]["Low"]),
                float(pred["probabilities"]["Medium"]),
                float(pred["probabilities"]["High"]),
            )
            for pred in predictions
        ],
    )
    db.commit()
    return assessment_id


def get_assessment_for_user(assessment_id: int, user_id: int) -> dict[str, Any] | None:
    """Fetch a single assessment and its 6 separate model predictions, enforcing ownership."""
    db = get_db()
    row = db.execute(
        """
        SELECT * FROM assessments
        WHERE id = ? AND user_id = ?
        """,
        (assessment_id, user_id),
    ).fetchone()
    if row is None:
        return None

    pred_rows = db.execute(
        """
        SELECT model_key, model_name, predicted_label, confidence,
               prob_low, prob_medium, prob_high
        FROM model_predictions
        WHERE assessment_id = ?
        ORDER BY id ASC
        """,
        (assessment_id,),
    ).fetchall()

    result = dict(row)
    result["predictions"] = [
        {
            "model_key": p["model_key"],
            "model_name": p["model_name"],
            "predicted_label": p["predicted_label"],
            "confidence": round(float(p["confidence"]), 4),
            "probabilities": {
                "Low": round(float(p["prob_low"]), 4),
                "Medium": round(float(p["prob_medium"]), 4),
                "High": round(float(p["prob_high"]), 4),
            },
        }
        for p in pred_rows
    ]
    return result


def get_batch_for_user(batch_id: int, user_id: int) -> dict[str, Any] | None:
    """Fetch a CSV upload batch with all its assessments and individual model predictions."""
    db = get_db()
    batch = db.execute(
        """
        SELECT * FROM upload_batches
        WHERE id = ? AND user_id = ?
        """,
        (batch_id, user_id),
    ).fetchone()
    if batch is None:
        return None

    assessment_rows = db.execute(
        """
        SELECT * FROM assessments
        WHERE batch_id = ? AND user_id = ?
        ORDER BY row_number ASC, id ASC
        """,
        (batch_id, user_id),
    ).fetchall()

    items: list[dict[str, Any]] = []
    for row in assessment_rows:
        pred_rows = db.execute(
            """
            SELECT model_key, model_name, predicted_label, confidence,
                   prob_low, prob_medium, prob_high
            FROM model_predictions
            WHERE assessment_id = ?
            ORDER BY id ASC
            """,
            (row["id"],),
        ).fetchall()
        item = dict(row)
        item["predictions"] = [
            {
                "model_key": p["model_key"],
                "model_name": p["model_name"],
                "predicted_label": p["predicted_label"],
                "confidence": round(float(p["confidence"]), 4),
                "probabilities": {
                    "Low": round(float(p["prob_low"]), 4),
                    "Medium": round(float(p["prob_medium"]), 4),
                    "High": round(float(p["prob_high"]), 4),
                },
            }
            for p in pred_rows
        ]
        items.append(item)

    result = dict(batch)
    result["assessments"] = items
    return result


def get_user_history(user_id: int, limit: int = 100) -> dict[str, Any]:
    """Fetch individual assessments and CSV batches belonging exclusively to user_id."""
    db = get_db()
    rows = db.execute(
        """
        SELECT * FROM assessments
        WHERE user_id = ? AND source_type = 'individual'
        ORDER BY created_at DESC, id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()

    individual: list[dict[str, Any]] = []
    for row in rows:
        preds = db.execute(
            """
            SELECT model_key, model_name, predicted_label, confidence
            FROM model_predictions
            WHERE assessment_id = ?
            ORDER BY id ASC
            """,
            (row["id"],),
        ).fetchall()
        item = dict(row)
        item["predictions"] = [dict(p) for p in preds]
        individual.append(item)

    batch_rows = db.execute(
        """
        SELECT * FROM upload_batches
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()

    counts = db.execute(
        """
        SELECT
            COUNT(*) AS total_assessments,
            SUM(CASE WHEN source_type = 'individual' THEN 1 ELSE 0 END) AS individual_count,
            SUM(CASE WHEN source_type = 'csv' THEN 1 ELSE 0 END) AS csv_count
        FROM assessments
        WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()

    return {
        "individual": individual,
        "batches": [dict(b) for b in batch_rows],
        "stats": {
            "total_assessments": int(counts["total_assessments"] or 0),
            "individual_count": int(counts["individual_count"] or 0),
            "csv_count": int(counts["csv_count"] or 0),
            "batch_count": len(batch_rows),
        },
    }


def delete_assessment_for_user(assessment_id: int, user_id: int) -> bool:
    """Delete an individual assessment owned by user_id."""
    db = get_db()
    cursor = db.execute(
        "DELETE FROM assessments WHERE id = ? AND user_id = ?",
        (assessment_id, user_id),
    )
    db.commit()
    return cursor.rowcount > 0


def delete_batch_for_user(batch_id: int, user_id: int) -> bool:
    """Delete a CSV upload batch (and cascaded assessments) owned by user_id."""
    db = get_db()
    cursor = db.execute(
        "DELETE FROM upload_batches WHERE id = ? AND user_id = ?",
        (batch_id, user_id),
    )
    db.commit()
    return cursor.rowcount > 0
