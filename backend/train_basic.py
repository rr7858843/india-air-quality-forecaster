import csv
import json
from pathlib import Path
from statistics import linear_regression

base_dir = Path(__file__).resolve().parent.parent
data_file = base_dir / "data" / "aqi_data.csv"

with open(data_file, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: (r["city"], r["date"]))

x, y = [], []
previous = {}

for row in rows:
    city = row["city"]

    try:
        aqi = float(row["aqi"])
    except (ValueError, TypeError):
        previous.pop(city, None)
        continue

    if city in previous:
        x.append(previous[city])
        y.append(aqi)

    previous[city] = aqi

slope, intercept = linear_regression(x, y)

model_dir = base_dir / "models"
model_dir.mkdir(exist_ok=True)

with open(model_dir / "basic_model.json", "w") as f:
    json.dump({
        "slope": slope,
        "intercept": intercept
    }, f)

print("Basic model trained successfully!")
print("Model saved in models folder.")