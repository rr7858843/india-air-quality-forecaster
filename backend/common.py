"""Shared configuration, data loading, splitting, and metric helpers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

CLEANED_DATA_FILE = DATA_DIR / "cleaned_data.csv"
AQI_DATA_FILE = DATA_DIR / "aqi_data.csv"
BASIC_MODEL_FILE = MODELS_DIR / "basic_model.json"
RF_MODEL_FILE = MODELS_DIR / "aqi_model.pkl"

CITIES: dict[str, tuple[float, float]] = {
    "Delhi": (28.61, 77.21),
    "Mumbai": (19.07, 72.87),
    "Kolkata": (22.57, 88.36),
    "Chennai": (13.08, 80.27),
    "Amritsar": (31.63, 74.87),
}

POLLUTANTS: tuple[str, ...] = ("pm2_5", "pm10", "nitrogen_dioxide")
REQUIRED_AQI_COLUMNS: frozenset[str] = frozenset({"date", "city", "aqi"})


def load_aqi_rows(data_file: Path = AQI_DATA_FILE) -> list[dict[str, str]]:
    """Load and validate rows from the daily AQI CSV file."""
    if not data_file.is_file():
        raise FileNotFoundError(f"AQI dataset not found: {data_file}")

    with data_file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"AQI dataset is empty or missing headers: {data_file}")

        missing = REQUIRED_AQI_COLUMNS.difference(reader.fieldnames)
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(
                f"AQI dataset is missing required column(s): {missing_list}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"AQI dataset contains no records: {data_file}")

    return rows


def build_lagged_records(rows: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Build city-wise (previous_aqi -> aqi) pairs sorted by city and date."""
    sorted_rows = sorted(
        rows,
        key=lambda row: (row.get("city", "").strip(), row.get("date", "").strip()),
    )

    records: list[dict[str, Any]] = []
    previous_by_city: dict[str, float] = {}

    for row in sorted_rows:
        city = row.get("city", "").strip()
        date_str = row.get("date", "").strip()
        raw_aqi = row.get("aqi", "").strip()

        if not city or not date_str:
            continue

        try:
            aqi = float(raw_aqi)
        except (ValueError, TypeError):
            previous_by_city.pop(city, None)
            continue

        if not math.isfinite(aqi):
            previous_by_city.pop(city, None)
            continue

        if city in previous_by_city:
            records.append(
                {
                    "date": date_str,
                    "city": city,
                    "previous_aqi": previous_by_city[city],
                    "aqi": aqi,
                }
            )

        previous_by_city[city] = aqi

    return records


def chronological_split(
    records: Sequence[dict[str, Any]],
    train_ratio: float = 0.8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Split lagged records chronologically by unique target dates."""
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")

    unique_dates = sorted({str(record["date"]) for record in records})
    if len(unique_dates) < 2:
        raise ValueError("At least 2 unique dates are required for a chronological split.")

    split_index = int(len(unique_dates) * train_ratio)
    split_index = min(max(split_index, 1), len(unique_dates) - 1)
    split_date = unique_dates[split_index]

    train_records = [r for r in records if str(r["date"]) < split_date]
    test_records = [r for r in records if str(r["date"]) >= split_date]

    if not train_records or not test_records:
        raise ValueError("Chronological split produced an empty train or test set.")

    return train_records, test_records, split_date


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_basic_model(model_file: Path = BASIC_MODEL_FILE) -> dict[str, float]:
    """Load and validate the linear regression baseline model JSON."""
    if not model_file.is_file():
        raise FileNotFoundError(f"Baseline model file not found: {model_file}")

    try:
        with model_file.open(encoding="utf-8") as handle:
            model = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in baseline model file: {model_file}") from exc

    if not isinstance(model, dict):
        raise ValueError("Baseline model JSON must be an object with slope and intercept.")

    slope = model.get("slope")
    intercept = model.get("intercept")
    if not (_is_valid_number(slope) and _is_valid_number(intercept)):
        raise ValueError("Baseline model must contain finite numeric 'slope' and 'intercept'.")

    return {"slope": float(slope), "intercept": float(intercept)}


def predict_linear_aqi(model: dict[str, float], last_aqi: float) -> float:
    """Estimate next-day AQI from the linear model, clamped to >= 0."""
    prediction = model["slope"] * last_aqi + model["intercept"]
    return max(0.0, prediction)


def get_latest_city_record(
    rows: Sequence[dict[str, str]],
    city: str,
) -> tuple[str, str, float] | None:
    """Return (city_name, latest_date, latest_aqi) for the given city, or None."""
    target = city.strip().lower()
    if not target:
        return None

    matching: list[tuple[str, str, float]] = []
    for row in rows:
        row_city = row.get("city", "").strip()
        row_date = row.get("date", "").strip()
        raw_aqi = row.get("aqi", "").strip()

        if row_city.lower() != target or not row_date or not raw_aqi:
            continue

        try:
            aqi_value = float(raw_aqi)
        except ValueError:
            continue

        if math.isfinite(aqi_value):
            matching.append((row_city, row_date, aqi_value))

    if not matching:
        return None

    matching.sort(key=lambda item: item[1])
    return matching[-1]


def compute_regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float]:
    """Compute MAE and RMSE for equal-length numeric sequences."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")

    errors = [actual - predicted for actual, predicted in zip(y_true, y_pred)]
    mae = sum(abs(err) for err in errors) / len(errors)
    rmse = math.sqrt(sum(err * err for err in errors) / len(errors))
    return {"mae": mae, "rmse": rmse}
