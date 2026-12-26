"""Flask API serving next-day AQI predictions from the baseline linear model."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify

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


def create_app(
    model_file: Path = BASIC_MODEL_FILE,
    data_file: Path = AQI_DATA_FILE,
) -> Flask:
    """Create and configure the Flask application."""
    flask_app = Flask(__name__)

    @flask_app.route("/")
    def home():
        return "India Air Quality Forecaster is running!"

    @flask_app.route("/predict/<city>")
    def predict(city: str):
        try:
            model = load_basic_model(model_file)
            rows = load_aqi_rows(data_file)
        except (FileNotFoundError, ValueError, OSError) as exc:
            flask_app.logger.error("Failed to load model or dataset: %s", exc)
            return jsonify({"error": "Prediction service unavailable"}), 500

        latest = get_latest_city_record(rows, city)
        if latest is None:
            return jsonify({"error": "City not found"}), 404

        city_name, latest_date, last_aqi = latest
        prediction = predict_linear_aqi(model, last_aqi)

        return jsonify(
            {
                "city": city_name,
                "latest_date": latest_date,
                "latest_aqi": round(last_aqi, 2),
                "next_day_estimated_aqi": round(prediction, 2),
            }
        )

    return flask_app


app = create_app()

if __name__ == "__main__":
    debug_enabled = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_enabled)
