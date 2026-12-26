"""Fetch hourly air quality data from Open-Meteo for configured Indian cities."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import requests

try:
    from .common import CITIES, DATA_DIR, POLLUTANTS
except ImportError:
    from common import CITIES, DATA_DIR, POLLUTANTS

OPEN_METEO_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
DEFAULT_PAST_DAYS = 30
DEFAULT_FORECAST_DAYS = 1
DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_TIMEOUT_SECONDS = 30


def fetch_city_data(
    session: requests.Session,
    city: str,
    latitude: float,
    longitude: float,
    past_days: int = DEFAULT_PAST_DAYS,
    forecast_days: int = DEFAULT_FORECAST_DAYS,
    timezone: str = DEFAULT_TIMEZONE,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> pd.DataFrame:
    """Fetch hourly pollutant readings for a single city."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(POLLUTANTS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": timezone,
    }

    response = session.get(OPEN_METEO_URL, params=params, timeout=timeout)
    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"Invalid JSON response received for {city}.") from exc

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not hourly:
        raise ValueError(f"API response for {city} is missing non-empty 'hourly' data.")

    df = pd.DataFrame(hourly)
    if df.empty or "time" not in df.columns:
        raise ValueError(f"Hourly dataset for {city} is empty or missing 'time' column.")

    df["city"] = city
    return df


def fetch_all_cities(
    cities: dict[str, tuple[float, float]] = CITIES,
    data_dir: Path = DATA_DIR,
) -> tuple[list[str], dict[str, str]]:
    """Fetch and save hourly CSV files for all configured cities."""
    data_dir.mkdir(parents=True, exist_ok=True)
    succeeded: list[str] = []
    errors: dict[str, str] = {}

    with requests.Session() as session:
        for city, (lat, lon) in cities.items():
            try:
                df = fetch_city_data(session, city, lat, lon)
                output_path = data_dir / f"{city}.csv"
                df.to_csv(output_path, index=False)
                succeeded.append(city)
                print(f"{city} data saved successfully! ({len(df)} rows)")
            except (requests.RequestException, ValueError, OSError) as exc:
                errors[city] = str(exc)
                print(f"Failed to fetch {city}: {exc}", file=sys.stderr)

    return succeeded, errors


def main() -> int:
    succeeded, errors = fetch_all_cities()
    if errors:
        print(
            f"Data collection finished with {len(errors)} failure(s) "
            f"and {len(succeeded)} success(es).",
            file=sys.stderr,
        )
        return 1

    print("Data collection completed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
