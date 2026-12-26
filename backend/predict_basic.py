"""Predict next-day AQI for a city using the baseline linear model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

try:
    from .common import (
        AQI_DATA_FILE,
        BASIC_MODEL_FILE,
        get_latest_city_record,
        load_aqi_rows,
        load_basic_model,
        predict_linear_aqi,
    )
except ImportError:
    from common import (
        AQI_DATA_FILE,
        BASIC_MODEL_FILE,
        get_latest_city_record,
        load_aqi_rows,
        load_basic_model,
        predict_linear_aqi,
    )


def predict_next_day_aqi(
    city: str = "Delhi",
    model_file: Path = BASIC_MODEL_FILE,
    data_file: Path = AQI_DATA_FILE,
) -> dict[str, str | float]:
    """Load the baseline model and predict next-day AQI for the requested city."""
    model = load_basic_model(model_file)
    rows = load_aqi_rows(data_file)
    latest = get_latest_city_record(rows, city)
    if latest is None:
        raise LookupError(f"City not found in AQI dataset: {city}")

    city_name, latest_date, last_aqi = latest
    prediction = predict_linear_aqi(model, last_aqi)
    return {
        "city": city_name,
        "latest_date": latest_date,
        "latest_aqi": round(last_aqi, 2),
        "next_day_estimated_aqi": round(prediction, 2),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict next-day AQI using the basic linear regression model."
    )
    parser.add_argument(
        "--city",
        default="Delhi",
        help="City name to predict (default: Delhi).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = predict_next_day_aqi(city=args.city)
    except (FileNotFoundError, ValueError, LookupError, OSError) as exc:
        print(f"Error generating prediction: {exc}", file=sys.stderr)
        return 1

    print(f"City: {result['city']}")
    print("Latest data date:", result["latest_date"])
    print("Latest AQI:", result["latest_aqi"])
    print("Next-day estimated AQI:", result["next_day_estimated_aqi"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
