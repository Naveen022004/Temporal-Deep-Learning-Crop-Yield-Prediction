import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

import nasa_power_environment as nasa


def api_payload():
    return {
        "properties": {
            "parameter": {
                "T2M": {"20240101": 20.0, "20240102": 22.0},
                "PRECTOTCORR": {"20240101": 1.0, "20240102": 3.0},
                "RH2M": {"20240101": 50.0, "20240102": 60.0},
                "ALLSKY_SFC_SW_DWN": {"20240101": 10.0, "20240102": 12.0},
            }
        }
    }


class NASAValidationTests(unittest.TestCase):
    @patch("nasa_power_environment.requests.get")
    def test_download_parses_daily_data_and_replaces_missing_sentinel(self, get):
        response = Mock()
        response.json.return_value = api_payload()
        get.return_value = response
        frame = nasa.download_nasa_power_year(2024, 22.9, 78.6)
        self.assertEqual(len(frame), 2)
        self.assertEqual(list(frame.columns), nasa.PARAMETERS)
        self.assertEqual(frame.iloc[0]["T2M"], 20.0)
        get.assert_called_once()
        self.assertEqual(get.call_args.kwargs["timeout"], 180)

    @patch("nasa_power_environment.requests.get")
    def test_download_rejects_incomplete_api_response(self, get):
        response = Mock()
        response.json.return_value = {"properties": {"parameter": {"T2M": {}}}}
        get.return_value = response
        with self.assertRaisesRegex(ValueError, "missing parameters"):
            nasa.download_nasa_power_year(2024)

    @patch("nasa_power_environment.requests.get")
    def test_download_propagates_http_errors(self, get):
        get.return_value.raise_for_status.side_effect = requests.HTTPError("bad response")
        with self.assertRaises(requests.HTTPError):
            nasa.download_nasa_power_year(2024)

    @patch("nasa_power_environment.requests.get")
    def test_invalid_year_fails_before_network_request(self, get):
        for year in (1980, nasa.pd.Timestamp.now().year + 1, "not-a-year"):
            with self.subTest(year=year):
                with self.assertRaises(ValueError):
                    nasa.download_nasa_power_year(year)
        get.assert_not_called()

    @patch("nasa_power_environment.requests.get")
    def test_invalid_coordinates_fail_before_network_request(self, get):
        for latitude, longitude in ((91, 0), (0, 181), (float("nan"), 0)):
            with self.subTest(latitude=latitude, longitude=longitude):
                with self.assertRaises(ValueError):
                    nasa.download_nasa_power_year(2024, latitude, longitude)
        get.assert_not_called()

    def test_reversed_year_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "less than or equal"):
            nasa.download_environmental_data(2024, 2023)

    @patch("nasa_power_environment.time.sleep")
    @patch("nasa_power_environment.download_nasa_power_year")
    def test_annual_aggregation_uses_expected_operations(self, download, _sleep):
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])
        daily = pd.DataFrame(
            {
                "T2M": [20.0, 22.0],
                "PRECTOTCORR": [1.0, 3.0],
                "RH2M": [50.0, 60.0],
                "ALLSKY_SFC_SW_DWN": [10.0, 12.0],
            },
            index=index,
        )
        download.return_value = daily
        annual = nasa.download_environmental_data(2024, 2024)
        self.assertEqual(annual.loc[0, "year"], 2024)
        self.assertEqual(annual.loc[0, "T2M"], 21.0)
        self.assertEqual(annual.loc[0, "PRECTOTCORR"], 4.0)
        self.assertEqual(annual.loc[0, "RH2M"], 55.0)
        self.assertEqual(annual.loc[0, "ALLSKY_SFC_SW_DWN"], 11.0)


if __name__ == "__main__":
    unittest.main()



class MultiRegionAggregationTests(unittest.TestCase):
    @patch("src.nasa_power_environment.download_environmental_data")
    def test_multiregion_weather_is_equal_mean_and_reports_coverage(self, download):
        from src.nasa_power_environment import (
            INDIA_WEATHER_SAMPLE,
            download_india_multiregion_environmental_data,
        )
        rows = []
        for index, region in enumerate(INDIA_WEATHER_SAMPLE):
            rows.append(pd.DataFrame({
                "year": [2020],
                "T2M": [20.0 + index],
                "PRECTOTCORR": [100.0 + index],
                "RH2M": [50.0 + index],
                "ALLSKY_SFC_SW_DWN": [10.0 + index],
            }))
        download.side_effect = rows
        result = download_india_multiregion_environmental_data(2020, 2020)
        self.assertEqual(result.loc[0, "weather_sample_count"], 5)
        self.assertAlmostEqual(result.loc[0, "T2M"], 22.0)
        self.assertAlmostEqual(result.loc[0, "PRECTOTCORR"], 102.0)

    @patch("src.nasa_power_environment.download_environmental_data")
    def test_multiregion_requires_three_available_points(self, download):
        from src.nasa_power_environment import download_india_multiregion_environmental_data
        download.side_effect = RuntimeError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "fewer than three"):
            download_india_multiregion_environmental_data(2020, 2020)
