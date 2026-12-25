import json
import csv
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent

with open(base_dir / "models" / "basic_model.json") as f:
    model = json.load(f)

with open(base_dir / "data" / "aqi_data.csv",
          newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

delhi = [
    r for r in rows
    if r["city"].strip().lower() == "delhi" and r["aqi"].strip()
]

delhi.sort(key=lambda r: r["date"])
latest = delhi[-1]
last_aqi = float(latest["aqi"])

prediction = model["slope"] * last_aqi + model["intercept"]

print("City: Delhi")
print("Latest data date:", latest["date"])
print("Latest AQI:", round(last_aqi, 2))
print("Next-day estimated AQI:", round(max(0, prediction), 2))