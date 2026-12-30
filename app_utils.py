"""Data loading and sequence utilities for the Streamlit dashboard."""
from __future__ import annotations

import io
import zipfile
from typing import Iterable

import numpy as np
import pandas as pd
import requests

FAOSTAT_URL = (
    "https://bulks-faostat.fao.org/production/"
    "Production_Crops_Livestock_E_All_Data_(Normalized).zip"
)
CROPS = ("Wheat", "Rice", "Maize")
ENVIRONMENT_COLUMNS = ("T2M", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN")


def convert_yield_to_tonnes_per_ha(values, units) -> pd.Series:
    """Convert supported FAOSTAT yield units to tonnes per hectare."""
    raw = pd.to_numeric(pd.Series(values), errors="coerce").reset_index(drop=True)
    unit_values = pd.Series(units).astype(str).str.lower().str.replace(
        " ", "", regex=False
    ).reset_index(drop=True)
    unit_factors = {
        "hg/ha": 10000.0,
        "kg/ha": 1000.0,
        "t/ha": 1.0,
        "tonne/ha": 1.0,
        "tonnes/ha": 1.0,
        "ton/ha": 1.0,
    }
    factors = unit_values.map(unit_factors)
    unsupported_units = sorted(unit_values.loc[factors.isna()].unique())
    if unsupported_units:
        raise ValueError(
            "Unsupported FAOSTAT yield units: " + ", ".join(unsupported_units)
        )
    return raw / factors


def load_faostat_yields() -> pd.DataFrame:
    """Download and normalize India's annual yields for the three study crops."""
    response = requests.get(FAOSTAT_URL, timeout=180)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        candidates = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv") and "all_data" in name.lower()
        ]
        if not candidates:
            raise ValueError("The FAOSTAT archive did not contain its normalized CSV.")
        with archive.open(candidates[0]) as csv_file:
            raw = pd.read_csv(csv_file, encoding="latin-1")

    required = {"Area", "Item", "Element", "Year", "Value", "Unit"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError("FAOSTAT file is missing columns: " + ", ".join(sorted(missing)))

    data = raw.loc[
        raw["Area"].eq("India")
        & raw["Item"].isin(CROPS)
        & raw["Element"].astype(str).str.contains("yield", case=False, na=False)
    ].copy()
    data = data.rename(
        columns={"Year": "year", "Item": "crop", "Value": "yield_raw", "Unit": "yield_unit"}
    )[["year", "crop", "yield_raw", "yield_unit"]]
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["yield_raw"] = pd.to_numeric(data["yield_raw"], errors="coerce")
    data = data.dropna(subset=["year", "yield_raw", "yield_unit"])
    data["year"] = data["year"].astype(int)
    is_hg_ha = data["yield_unit"].astype(str).str.contains(
        "hg/ha", case=False, na=False
    )
    data["yield_tonnes_per_ha"] = convert_yield_to_tonnes_per_ha(
        data["yield_raw"], data["yield_unit"]
    ).to_numpy()
    data = data.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["yield_tonnes_per_ha"]
    )
    data = data.loc[data["yield_tonnes_per_ha"] > 0]
    if data.empty:
        raise ValueError("No India Wheat, Rice, or Maize yield rows were found in FAOSTAT.")
    return data.sort_values(["crop", "year"]).reset_index(drop=True)


def merge_yield_and_weather(
    yields: pd.DataFrame, weather: pd.DataFrame
) -> pd.DataFrame:
    """Join annual FAOSTAT yield and NASA POWER features by calendar year."""
    required_weather = {"year", *ENVIRONMENT_COLUMNS}
    missing = required_weather.difference(weather.columns)
    if missing:
        raise ValueError("NASA POWER data is missing columns: " + ", ".join(sorted(missing)))
    merged = yields.merge(weather, on="year", how="inner")
    merged = merged.replace([np.inf, -np.inf], np.nan)
    return merged.dropna(
        subset=["yield_tonnes_per_ha", *ENVIRONMENT_COLUMNS]
    ).sort_values(["crop", "year"]).reset_index(drop=True)


def create_samples(
    merged: pd.DataFrame, sequence_length: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Create consecutive-year samples matching the notebook's temporal setup."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    crop_names = sorted(merged["crop"].dropna().unique().tolist())
    crop_to_id = {crop: index for index, crop in enumerate(crop_names)}
    features: list[np.ndarray] = []
    targets: list[float] = []
    target_years: list[int] = []
    crop_ids: list[int] = []

    for crop in crop_names:
        part = merged.loc[merged["crop"].eq(crop)].sort_values("year").reset_index(drop=True)
        for index in range(sequence_length, len(part)):
            years = part.loc[index - sequence_length:index - 1, "year"].to_numpy()
            if not np.all(np.diff(years) == 1):
                continue
            history = part.loc[
                index - sequence_length:index - 1, list(ENVIRONMENT_COLUMNS)
            ].to_numpy(dtype=np.float32)
            if not np.isfinite(history).all():
                continue
            features.append(history)
            targets.append(float(part.loc[index, "yield_tonnes_per_ha"]))
            target_years.append(int(part.loc[index, "year"]))
            crop_ids.append(crop_to_id[crop])

    if not features:
        empty = np.empty((0, sequence_length, len(ENVIRONMENT_COLUMNS)), dtype=np.float32)
        return empty, np.array([]), np.array([], dtype=int), np.array([], dtype=int), crop_names

    X = np.asarray(features, dtype=np.float32)
    ids = np.asarray(crop_ids, dtype=int)
    one_hot = np.eye(len(crop_names), dtype=np.float32)[ids]
    crop_features = np.repeat(one_hot[:, None, :], sequence_length, axis=1)
    X = np.concatenate([X, crop_features], axis=2)
    return (
        X,
        np.asarray(targets, dtype=np.float32),
        np.asarray(target_years, dtype=int),
        ids,
        crop_names,
    )


def chronological_split(years: Iterable[int], test_fraction: float = 0.2):
    """Return chronological train/test masks without shuffling observations."""
    years = np.asarray(list(years), dtype=int)
    if len(years) < 3:
        raise ValueError("At least three temporal samples are required.")
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.5.")
    unique_years = np.sort(np.unique(years))
    split_index = max(1, int(len(unique_years) * (1 - test_fraction)) - 1)
    split_year = unique_years[split_index]
    train = years <= split_year
    test = years > split_year
    if train.sum() < 8 or test.sum() < 2:
        order = np.argsort(years, kind="stable")
        cut = max(2, min(len(years) - 2, int(len(years) * (1 - test_fraction))))
        train = np.zeros(len(years), dtype=bool)
        train[order[:cut]] = True
        test = ~train
    if train.sum() < 8 or test.sum() < 2:
        raise ValueError(
            f"Not enough samples for evaluation (train={train.sum()}, test={test.sum()})."
        )
    return train, test
