import requests
import pandas as pd
from pathlib import Path

cities = {
    "Delhi": (28.61, 77.21),
    "Mumbai": (19.07, 72.87),
    "Kolkata": (22.57, 88.36),
    "Chennai": (13.08, 80.27),
    "Amritsar": (31.63, 74.87)
}

url = "https://air-quality-api.open-meteo.com/v1/air-quality"

data_dir = Path(__file__).resolve().parent.parent / "data"
data_dir.mkdir(exist_ok=True)

for city, (lat, lon) in cities.items():
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5,pm10,nitrogen_dioxide",
        "past_days": 30,
        "forecast_days": 1,
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    hourly = response.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["city"] = city

    df.to_csv(data_dir / f"{city}.csv", index=False)
    print(f"{city} data saved successfully!")

print("Data collection completed!")