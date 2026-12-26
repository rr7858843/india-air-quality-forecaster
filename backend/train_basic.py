"""Train or evaluate the standard-library Linear Regression AQI baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import StatisticsError, linear_regression
import sys
from typing import Sequence

try:
    from .common import (
        AQI_DATA_FILE,
        BASIC_MODEL_FILE,
        build_lagged_records,
        chronological_split,
        compute_regression_metrics,
        load_aqi_rows,
        predict_linear_aqi,
    )
except ImportError:
    from common import (
        AQI_DATA_FILE,
        BASIC_MODEL_FILE,
        build_lagged_records,
        chronological_split,
        compute_regression_metrics,
        load_aqi_rows,
        predict_linear_aqi,
    )


def fit_linear_regression(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Fit a simple linear regression model mapping previous_aqi -> aqi."""
    if len(x) < 2 or len(x) != len(y):
        raise ValueError("At least 2 matched (x, y) pairs are required to fit linear regression.")

    try:
        slope, intercept = linear_regression(x, y)
    except StatisticsError as exc:
        raise ValueError(f"Unable to fit linear regression: {exc}") from exc

    return {"slope": float(slope), "intercept": float(intercept)}


def save_basic_model(model: dict[str, float], output_path: Path = BASIC_MODEL_FILE) -> None:
    """Save the linear baseline coefficients to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(model, handle)


def evaluate_on_chronological_split(
    records: Sequence[dict[str, object]],
    train_ratio: float = 0.8,
) -> tuple[dict[str, float], dict[str, float], str, int, int]:
    """Fit and evaluate linear regression on a chronological split without saving."""
    train_records, test_records, split_date = chronological_split(records, train_ratio=train_ratio)
    x_train = [float(r["previous_aqi"]) for r in train_records]
    y_train = [float(r["aqi"]) for r in train_records]
    x_test = [float(r["previous_aqi"]) for r in test_records]
    y_test = [float(r["aqi"]) for r in test_records]

    model = fit_linear_regression(x_train, y_train)
    predictions = [predict_linear_aqi(model, prev_aqi) for prev_aqi in x_test]
    metrics = compute_regression_metrics(y_test, predictions)
    return model, metrics, split_date, len(train_records), len(test_records)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the Linear Regression baseline model."
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate on the chronological split without overwriting models/basic_model.json.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        rows = load_aqi_rows(AQI_DATA_FILE)
        records = build_lagged_records(rows)

        if args.evaluate_only:
            model, metrics, split_date, n_train, n_test = evaluate_on_chronological_split(records)
            print(f"Chronological split date: {split_date} (train={n_train}, test={n_test})")
            print(f"Linear Regression slope={model['slope']:.6f}, intercept={model['intercept']:.6f}")
            print(f"Test MAE:  {metrics['mae']:.2f}")
            print(f"Test RMSE: {metrics['rmse']:.2f}")
            return 0

        x = [float(r["previous_aqi"]) for r in records]
        y = [float(r["aqi"]) for r in records]
        model = fit_linear_regression(x, y)
        save_basic_model(model, BASIC_MODEL_FILE)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error training basic model: {exc}", file=sys.stderr)
        return 1

    print("Basic model trained successfully!")
    print("Model saved in models folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
