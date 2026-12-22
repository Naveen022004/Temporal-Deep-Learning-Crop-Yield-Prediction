"""Utilities for downloading and aggregating NASA POWER daily point data."""
import time

import numpy as np
import pandas as pd
import requests

LAT, LON = 22.9734, 78.6569
PARAMETERS = ["T2M", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN"]
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def _validate_location(latitude, longitude):
    """Reject invalid coordinates before making a network request."""
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be numeric.") from exc

    if not np.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Latitude must be finite and between -90 and 90.")
    if not np.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Longitude must be finite and between -180 and 180.")
    return latitude, longitude


def _validate_year(year):
    """Return an integer year accepted by the NASA POWER daily API."""
    if isinstance(year, bool):
        raise ValueError("Year must be an integer.")
    try:
        parsed = int(year)
    except (TypeError, ValueError) as exc:
        raise ValueError("Year must be an integer.") from exc
    if parsed != year or not 1981 <= parsed <= pd.Timestamp.now().year:
        raise ValueError(
            f"Year must be between 1981 and {pd.Timestamp.now().year}."
        )
    return parsed


def download_nasa_power_year(year, latitude=LAT, longitude=LON):
    """Download one calendar year and return validated daily observations."""
    year = _validate_year(year)
    latitude, longitude = _validate_location(latitude, longitude)
    params = {
        "parameters": ",".join(PARAMETERS),
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
    }

    response = requests.get(NASA_POWER_URL, params=params, timeout=180)
    response.raise_for_status()
    try:
        payload = response.json()
        parameter_data = payload["properties"]["parameter"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("NASA POWER response is missing properties.parameter data.") from exc

    if not isinstance(parameter_data, dict):
        raise ValueError("NASA POWER parameter data must be a mapping.")

    missing = [name for name in PARAMETERS if name not in parameter_data]
    if missing:
        raise ValueError(
            "NASA POWER response is missing parameters: " + ", ".join(missing)
        )

    frame = pd.DataFrame(parameter_data)
    if frame.empty:
        raise ValueError(f"NASA POWER returned no daily observations for {year}.")

    frame.index = pd.to_datetime(
        frame.index.astype(str), format="%Y%m%d", errors="coerce"
    )
    frame = frame.loc[frame.index.notna(), PARAMETERS].replace(-999, np.nan)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    if frame.empty:
        raise ValueError(f"NASA POWER returned no valid dates for {year}.")
    return frame


def download_environmental_data(start_year, end_year, latitude=LAT, longitude=LON):
    """Download available years and aggregate daily values into annual features."""
    start_year = _validate_year(start_year)
    end_year = _validate_year(end_year)
    latitude, longitude = _validate_location(latitude, longitude)
    if start_year > end_year:
        raise ValueError("start_year must be less than or equal to end_year.")

    frames = []
    for year in range(start_year, end_year + 1):
        try:
            frames.append(
                download_nasa_power_year(year, latitude=latitude, longitude=longitude)
            )
            print(f"Downloaded {year}")
            time.sleep(0.2)
        except (requests.RequestException, ValueError, KeyError) as error:
            print(f"Skipping {year}: {error}")

    if not frames:
        raise RuntimeError("No NASA POWER data could be downloaded for the requested years.")

    weather = pd.concat(frames).sort_index()
    annual = weather.resample("YE").agg({
        "T2M": "mean",
        "PRECTOTCORR": "sum",
        "RH2M": "mean",
        "ALLSKY_SFC_SW_DWN": "mean",
    }).reset_index()
    annual["year"] = annual["index"].dt.year
    return annual.drop(columns="index")


if __name__ == "__main__":
    data = download_environmental_data(2000, 2024)
    data.to_csv("nasa_power_environmental_data.csv", index=False)
    print(data.head())
