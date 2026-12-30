import numpy as np
import pandas as pd
import pytest

from app_utils import (
    chronological_split,
    convert_yield_to_tonnes_per_ha,
    create_samples,
    merge_yield_and_weather,
)


def sample_data():
    rows = []
    for crop in ("Wheat", "Rice"):
        for year in range(2000, 2010):
            rows.append({
                "year": year,
                "crop": crop,
                "yield_tonnes_per_ha": 2.0 + (year - 2000) * 0.1,
                "T2M": 20.0 + year - 2000,
                "PRECTOTCORR": 500.0 + year,
                "RH2M": 55.0,
                "ALLSKY_SFC_SW_DWN": 18.0,
            })
    return pd.DataFrame(rows)


def test_create_samples_uses_consecutive_years_and_crop_features():
    X, y, years, crop_ids, crops = create_samples(sample_data(), sequence_length=3)
    assert X.shape == (14, 3, 6)
    assert len(y) == len(years) == len(crop_ids) == 14
    assert crops == ["Rice", "Wheat"]
    assert np.isfinite(X).all()


def test_create_samples_skips_year_gaps():
    data = sample_data()
    data = data.loc[~((data["crop"] == "Wheat") & (data["year"] == 2005))]
    X, _, years, crop_ids, crops = create_samples(data, sequence_length=3)
    wheat_id = crops.index("Wheat")
    assert not any((year == 2007) and (crop_id == wheat_id) for year, crop_id in zip(years, crop_ids))


def test_chronological_split_keeps_train_before_test():
    _, _, years, _, _ = create_samples(sample_data(), sequence_length=3)
    train, test = chronological_split(years)
    assert train.sum() >= 8
    assert test.sum() >= 2
    assert years[train].max() <= years[test].max()


def test_merge_requires_weather_columns():
    yields = sample_data()[["year", "crop", "yield_tonnes_per_ha"]]
    with pytest.raises(ValueError, match="NASA POWER data is missing"):
        merge_yield_and_weather(yields, pd.DataFrame({"year": [2000]}))



def test_yield_units_are_converted_to_tonnes_per_hectare():
    converted = convert_yield_to_tonnes_per_ha(
        [38117, 3811.7, 3.8117, 3.8117],
        ["hg/ha", "kg/ha", "t/ha", "tonnes/ha"],
    )
    np.testing.assert_allclose(converted.to_numpy(), [3.8117] * 4)


def test_unknown_yield_unit_fails_instead_of_being_mislabeled():
    with pytest.raises(ValueError, match="Unsupported FAOSTAT yield units"):
        convert_yield_to_tonnes_per_ha([3811.7], ["unknown unit"])
