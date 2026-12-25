import pandas as pd
from pathlib import Path

data_dir = Path(__file__).resolve().parent.parent / "data"

df = pd.read_csv(data_dir / "cleaned_data.csv")

def calculate_aqi(pm):
    if pd.isna(pm):
        return None

    if pm <= 30:
        return round(pm * 50 / 30)
    elif pm <= 60:
        return round(50 + (pm - 30) * 50 / 30)
    elif pm <= 90:
        return round(100 + (pm - 60) * 100 / 30)
    elif pm <= 120:
        return round(200 + (pm - 90) * 100 / 30)
    elif pm <= 250:
        return round(300 + (pm - 120) * 100 / 130)
    else:
        return min(500, round(400 + (pm - 250) * 100 / 250))

df["aqi"] = df["pm2_5"].apply(calculate_aqi)

df.to_csv(data_dir / "aqi_data.csv", index=False)

print("AQI calculation completed!")
print(df[["date", "city", "aqi"]].head(10))