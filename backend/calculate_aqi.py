"""Compute daily PM2.5-based AQI values using Indian CPCB-style breakpoints."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

try:
    from .common import AQI_DATA_FILE, CLEANED_DATA_FILE
except ImportError:
    from common import AQI_DATA_FILE, CLEANED_DATA_FILE

# (conc_low, conc_high, aqi_low, aqi_high)
PM25_BREAKPOINTS: tuple[tuple[float, float, int, int], ...] = (
    (0.0, 30.0, 0, 50),
    (30.0, 60.0, 50, 100),
    (60.0, 90.0, 100, 200),
    (90.0, 120.0, 200, 300),
    (120.0, 250.0, 300, 400),
    (250.0, 500.0, 400, 500),
)


def calculate_aqi(pm: float | None) -> int | None:
    """Convert a daily PM2.5 concentration (ug/m^3) to an AQI integer (0-500)."""
    if pm is None or pd.isna(pm):
        return None

    value = float(pm)
    if value < 0:
        return None

    for conc_low, conc_high, aqi_low, aqi_high in PM25_BREAKPOINTS:
        if value <= conc_high:
            scaled = aqi_low + (value - conc_low) * (aqi_high - aqi_low) / (
                conc_high - conc_low
            )
            return round(scaled)

    # Above 500 ug/m^3, cap at 500 (preserving original breakpoint scaling formula).
    return min(500, round(400 + (value - 250.0) * 100.0 / 250.0))


def generate_aqi_dataset(
    input_path: Path = CLEANED_DATA_FILE,
    output_path: Path = AQI_DATA_FILE,
) -> pd.DataFrame:
    """Read cleaned daily pollutant data, compute AQI, and save the result."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    if "pm2_5" not in df.columns:
        raise ValueError(f"{input_path.name} is missing required 'pm2_5' column.")

    df["pm2_5"] = pd.to_numeric(df["pm2_5"], errors="coerce")
    df["aqi"] = df["pm2_5"].apply(calculate_aqi)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> int:
    try:
        df = generate_aqi_dataset()
    except (FileNotFoundError, ValueError, OSError, pd.errors.EmptyDataError) as exc:
        print(f"Error during AQI calculation: {exc}", file=sys.stderr)
        return 1

    print("AQI calculation completed!")
    preview_cols = [col for col in ("date", "city", "aqi") if col in df.columns]
    print(df[preview_cols].head(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
