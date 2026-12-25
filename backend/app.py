from flask import Flask, jsonify
from pathlib import Path
import csv
import json

app = Flask(__name__)

base_dir = Path(__file__).resolve().parent.parent

@app.route("/")
def home():
    return "India Air Quality Forecaster is running!"

@app.route("/predict/<city>")
def predict(city):
    with open(base_dir / "models" / "basic_model.json") as f:
        model = json.load(f)

    with open(base_dir / "data" / "aqi_data.csv",
              newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    records = [
        r for r in rows
        if r["city"].strip().lower() == city.lower()
        and r["aqi"].strip()
    ]

    if not records:
        return jsonify({"error": "City not found"}), 404

    records.sort(key=lambda r: r["date"])
    latest = records[-1]
    last_aqi = float(latest["aqi"])

    prediction = model["slope"] * last_aqi + model["intercept"]

    return jsonify({
        "city": latest["city"],
        "latest_date": latest["date"],
        "latest_aqi": round(last_aqi, 2),
        "next_day_estimated_aqi": round(max(0, prediction), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)