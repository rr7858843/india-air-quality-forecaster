"""Train the Random Forest AQI model and compare it against baselines."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

try:
    from .common import (
        AQI_DATA_FILE,
        RF_MODEL_FILE,
        build_lagged_records,
        chronological_split,
        compute_regression_metrics,
        load_aqi_rows,
    )
except ImportError:
    from common import (
        AQI_DATA_FILE,
        RF_MODEL_FILE,
        build_lagged_records,
        chronological_split,
        compute_regression_metrics,
        load_aqi_rows,
    )

FEATURE_COLUMNS: list[str] = ["previous_aqi"]
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_N_ESTIMATORS = 100
DEFAULT_RANDOM_STATE = 42


def prepare_feature_frames(records: Sequence[dict[str, Any]]) -> tuple[pd.DataFrame, pd.Series]:
    """Convert lagged records into scikit-learn feature and target objects."""
    if not records:
        raise ValueError("Cannot build feature frames from empty records.")

    frame = pd.DataFrame(records)
    return frame[FEATURE_COLUMNS], frame["aqi"].astype(float)


def train_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> RandomForestRegressor:
    """Fit a Random Forest regressor on the training split."""
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def train_linear_baseline(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> LinearRegression:
    """Fit a Linear Regression baseline on the same training split."""
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


def evaluate_and_compare(
    train_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
) -> tuple[RandomForestRegressor, list[dict[str, Any]]]:
    """Train Random Forest and Linear Regression, then evaluate with Persistence."""
    x_train, y_train = prepare_feature_frames(train_records)
    x_test, y_test = prepare_feature_frames(test_records)

    rf_model = train_random_forest(x_train, y_train)
    lr_model = train_linear_baseline(x_train, y_train)

    y_true = y_test.tolist()
    persistence_preds = x_test["previous_aqi"].astype(float).tolist()
    lr_preds = [max(0.0, float(pred)) for pred in lr_model.predict(x_test)]
    rf_preds = [max(0.0, float(pred)) for pred in rf_model.predict(x_test)]

    comparisons = [
        {
            "model": "Persistence (previous_aqi)",
            **compute_regression_metrics(y_true, persistence_preds),
        },
        {
            "model": "Linear Regression (train split)",
            **compute_regression_metrics(y_true, lr_preds),
        },
        {
            "model": "Random Forest (n=100)",
            **compute_regression_metrics(y_true, rf_preds),
        },
    ]

    return rf_model, comparisons


def save_model(model: Any, output_path: Path = RF_MODEL_FILE) -> None:
    """Persist trained model artifact using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def print_comparison(
    comparisons: Sequence[dict[str, Any]],
    train_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    split_date: str,
) -> None:
    """Print chronological split summary and MAE/RMSE comparison table."""
    train_dates = sorted({str(r["date"]) for r in train_records})
    test_dates = sorted({str(r["date"]) for r in test_records})

    print(
        f"Chronological split ({int(DEFAULT_TRAIN_RATIO * 100)}/"
        f"{int(round((1 - DEFAULT_TRAIN_RATIO) * 100))}): "
        f"split_date={split_date}"
    )
    print(f"Train: {train_dates[0]} to {train_dates[-1]} ({len(train_records)} rows, {len(train_dates)} dates)")
    print(f"Test:  {test_dates[0]} to {test_dates[-1]} ({len(test_records)} rows, {len(test_dates)} dates)")
    print()
    print(f"{'Model':<34} {'MAE':>8} {'RMSE':>8}")
    print("-" * 52)
    for row in comparisons:
        print(f"{row['model']:<34} {row['mae']:>8.2f} {row['rmse']:>8.2f}")


def main() -> int:
    try:
        rows = load_aqi_rows(AQI_DATA_FILE)
        records = build_lagged_records(rows)
        train_records, test_records, split_date = chronological_split(
            records,
            train_ratio=DEFAULT_TRAIN_RATIO,
        )
        rf_model, comparisons = evaluate_and_compare(train_records, test_records)
        save_model(rf_model, RF_MODEL_FILE)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error training Random Forest model: {exc}", file=sys.stderr)
        return 1

    print("Model training completed!")
    print_comparison(comparisons, train_records, test_records, split_date)
    print(f"\nModel saved successfully to {RF_MODEL_FILE}!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
