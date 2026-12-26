"""Input validation helpers for authentication, assessment forms, and CSV uploads."""

from __future__ import annotations

import csv
import io
import math
import re
from typing import Any

from config import ALLOWED_VALUES, FEATURE_COLUMNS, NUMERIC_BOUNDS

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

FRIENDLY_LABELS = {
    "age": "Age",
    "sleep_duration": "Sleep duration",
    "screen_time": "Screen time",
    "stress_level": "Stress level",
    "social_interaction": "Social interaction",
    "parental_support": "Parental support",
    "hungry_sleep": "Going to sleep hungry",
    "orphan_status": "Orphan status",
    "physical_activity": "Physical activity",
    "eating_habits": "Eating habits",
    "sleep_quality": "Sleep quality",
}


def validate_registration(full_name: str, email: str, password: str, confirm_password: str) -> dict[str, str]:
    """Validate user registration fields and return field -> error message dict."""
    errors: dict[str, str] = {}

    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()

    if len(clean_name) < 2:
        errors["full_name"] = "Full name must be at least 2 characters long."
    elif len(clean_name) > 80:
        errors["full_name"] = "Full name cannot exceed 80 characters."

    if not clean_email:
        errors["email"] = "Email address is required."
    elif len(clean_email) > 120 or not EMAIL_RE.match(clean_email):
        errors["email"] = "Please enter a valid email address (for example, name@example.com)."

    if not password:
        errors["password"] = "Password is required."
    elif len(password) < 8:
        errors["password"] = "Password must be at least 8 characters long."
    elif not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        errors["password"] = "Password must include at least one letter and one number."

    if not confirm_password:
        errors["confirm_password"] = "Please confirm your password."
    elif password != confirm_password:
        errors["confirm_password"] = "Passwords do not match."

    return errors


def validate_login(email: str, password: str) -> dict[str, str]:
    """Validate login fields."""
    errors: dict[str, str] = {}
    clean_email = (email or "").strip().lower()

    if not clean_email or not EMAIL_RE.match(clean_email):
        errors["email"] = "Please enter a valid registered email address."
    if not password:
        errors["password"] = "Please enter your password."
    return errors


def _normalize_category(raw_value: Any, allowed: list[str]) -> str | None:
    """Case-insensitively match a string value against allowed canonical labels."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    lookup = {item.lower(): item for item in allowed}
    return lookup.get(text.lower())


def validate_assessment_record(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Validate a single 11-feature assessment dictionary.

    Returns (cleaned_dict_or_None, field_errors_dict).
    """
    cleaned: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for col, rules in NUMERIC_BOUNDS.items():
        label = FRIENDLY_LABELS[col]
        raw_val = raw.get(col)
        text = "" if raw_val is None else str(raw_val).strip()

        if text == "":
            errors[col] = f"{label} is required."
            continue

        try:
            num = float(text)
        except ValueError:
            errors[col] = f"{label} must be a valid number (got '{text}')."
            continue

        if not math.isfinite(num):
            errors[col] = f"{label} must be a finite number."
            continue

        if rules["integer"]:
            if not num.is_integer():
                errors[col] = f"{label} must be a whole number (got '{text}')."
                continue
            int_val = int(num)
            if int_val < rules["min"] or int_val > rules["max"]:
                errors[col] = (
                    f"{label} must be between {rules['min']} and {rules['max']} {rules['unit']}."
                )
                continue
            cleaned[col] = int_val
        else:
            if num < rules["min"] or num > rules["max"]:
                errors[col] = (
                    f"{label} must be between {rules['min']} and {rules['max']} {rules['unit']}."
                )
                continue
            cleaned[col] = round(num, 2)

    for col, allowed in ALLOWED_VALUES.items():
        label = FRIENDLY_LABELS[col]
        raw_val = raw.get(col)
        text = "" if raw_val is None else str(raw_val).strip()

        if text == "":
            errors[col] = f"{label} is required. Choose one of: {', '.join(allowed)}."
            continue

        matched = _normalize_category(text, allowed)
        if matched is None:
            errors[col] = f"{label} must be one of: {', '.join(allowed)} (got '{text}')."
            continue
        cleaned[col] = matched

    if errors:
        return None, errors
    return cleaned, {}


def parse_and_validate_csv(file_bytes: bytes, max_rows: int = 500) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse an uploaded CSV file and validate all required columns and rows.

    Returns (valid_rows_with_row_number, list_of_error_messages).
    Optional 'risk_level' column is safely ignored during screening.
    """
    errors: list[str] = []
    if not file_bytes:
        return [], ["The uploaded CSV file is empty."]

    try:
        decoded = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            decoded = file_bytes.decode("latin-1")
        except UnicodeDecodeError:
            return [], ["Could not read CSV file encoding. Please save the file as UTF-8 CSV."]

    stream = io.StringIO(decoded, newline="")
    reader = csv.DictReader(stream)

    if not reader.fieldnames:
        return [], ["CSV file must include a header row with the 11 required columns."]

    header_map: dict[str, str] = {}
    for col in reader.fieldnames:
        if col is not None:
            cleaned_header = col.strip().lower()
            header_map[cleaned_header] = col

    missing_cols = [col for col in FEATURE_COLUMNS if col not in header_map]
    if missing_cols:
        return [], [
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Download the sample CSV to check the exact format."
        ]

    valid_rows: list[dict[str, Any]] = []
    data_row_count = 0

    for idx, row in enumerate(reader, start=2):  # Row 1 is header
        # Skip completely blank lines safely
        if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue

        data_row_count += 1
        if data_row_count > max_rows:
            errors.append(
                f"CSV contains more than {max_rows} rows. Please split your file into smaller batches (max {max_rows} rows)."
            )
            break

        extracted = {col: row.get(header_map[col], "") for col in FEATURE_COLUMNS}
        cleaned, row_errors = validate_assessment_record(extracted)

        if row_errors:
            for col, message in row_errors.items():
                errors.append(f"Row {idx} ({col}): {message}")
        elif cleaned is not None:
            valid_rows.append({"row_number": idx, "data": cleaned})

    if data_row_count == 0 and not errors:
        errors.append("CSV header is valid, but no data rows were found.")

    return valid_rows, errors
