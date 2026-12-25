import pandas as pd
from pathlib import Path

data_dir = Path(__file__).resolve().parent.parent / "data"

files = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Amritsar"]
all_data = []

for city in files:
    df = pd.read_csv(data_dir / f"{city}.csv")

    df["time"] = pd.to_datetime(df["time"])

    pollutants = ["pm2_5", "pm10", "nitrogen_dioxide"]

    for col in pollutants:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("time")
    df[pollutants] = df[pollutants].interpolate(
        limit_direction="both"
    )

    df["date"] = df["time"].dt.date

    daily = df.groupby("date")[pollutants].mean().reset_index()
    daily["city"] = city

    all_data.append(daily)

result = pd.concat(all_data, ignore_index=True)
result.to_csv(data_dir / "cleaned_data.csv", index=False)

print("Data preprocessing completed!")
print(result.head())