"""Clean hourly city air quality CSV files and aggregate to daily averages."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

import pandas as pd

try:
    from .common import CITIES, CLEANED_DATA_FILE, DATA_DIR, POLLUTANTS
except ImportError:
    from common import CITIES, CLEANED_DATA_FILE, DATA_DIR, POLLUTANTS

REQUIRED_COLUMNS: tuple[str, ...] = ("time", *POLLUTANTS)


def preprocess_city(city: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load, validate, interpolate, and aggregate hourly readings for one city."""
    input_path = data_dir / f"{city}.csv"
    if not input_path.is_file():
        raise FileNotFoundError(f"City data file not found: {input_path}")

    df = pd.read_csv(input_path)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"{input_path.name} is missing required column(s): {', '.join(missing_columns)}"
        )

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    invalid_times = int(df["time"].isna().sum())
    if invalid_times:
        print(f"Warning: dropping {invalid_times} row(s) with invalid timestamps in {city}.")
        df = df.dropna(subset=["time"])

    if df.empty:
        raise ValueError(f"No valid timestamped records found for {city}.")

    pollutant_cols = list(POLLUTANTS)
    for col in pollutant_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("time")

    missing_before = int(df[pollutant_cols].isna().sum().sum())
    df[pollutant_cols] = df[pollutant_cols].interpolate(limit_direction="both")
    missing_after = int(df[pollutant_cols].isna().sum().sum())
    if missing_before:
        print(
            f"{city}: interpolated {missing_before - missing_after} missing value(s)"
            + (f" ({missing_after} still missing)" if missing_after else "")
        )

    df["date"] = df["time"].dt.date
    daily = df.groupby("date", as_index=False)[pollutant_cols].mean()
    daily["city"] = city
    return daily


def preprocess_all(
    cities: Sequence[str] = tuple(CITIES.keys()),
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Preprocess all configured city datasets and combine into one DataFrame."""
    all_daily: list[pd.DataFrame] = []
    for city in cities:
        all_daily.append(preprocess_city(city, data_dir=data_dir))

    if not all_daily:
        raise ValueError("No city datasets were provided for preprocessing.")

    return pd.concat(all_daily, ignore_index=True)


def save_cleaned_data(df: pd.DataFrame, output_path: Path = CLEANED_DATA_FILE) -> None:
    """Persist cleaned daily dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> int:
    try:
        result = preprocess_all()
        save_cleaned_data(result)
    except (FileNotFoundError, ValueError, OSError, pd.errors.EmptyDataError) as exc:
        print(f"Error during preprocessing: {exc}", file=sys.stderr)
        return 1

    print("Data preprocessing completed!")
    print(result.head())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
