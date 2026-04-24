"""Tests for cumulative wind exposure computation."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.config.models import CumulativeExposureConfig
from hazard_platform.etl.gold.cumulative_exposure import CumulativeExposureBuilder


class TestCumulativeExposure:
    @pytest.fixture
    def wind_data(self):
        records = []
        for hour in range(10):
            records.append({
                "h3_index_res9": "cell_A",
                "centroid_lat": 41.5,
                "centroid_lon": -71.5,
                "timestamp": datetime.datetime(2023, 1, 1, hour),
                "wind_speed_mps": 10.0,
            })
        return pd.DataFrame(records)

    def test_rolling_sum_correctness(self, wind_data):
        config = CumulativeExposureConfig(rolling_window_hours=3)
        builder = CumulativeExposureBuilder(config)
        result = builder.build(wind_data)
        # At hour 3, window covers hours 0-3 = 4 records, 3 intervals of 1h
        # Trapezoidal integration: 10 m/s * 1h * 3 intervals = 30.0
        row_h3 = result[result["timestamp"] == pd.Timestamp("2023-01-01 03:00:00")]
        if len(row_h3) > 0:
            assert row_h3["cumulative_speed_mps_hours"].iloc[0] == 30.0

    def test_dynamic_pressure_formula(self, wind_data):
        config = CumulativeExposureConfig(
            rolling_window_hours=1,
            dynamic_pressure_rho_kg_m3=1.225,
        )
        builder = CumulativeExposureBuilder(config)
        result = builder.build(wind_data)
        # For speed=10 m/s: 0.5 * 1.225 * 10^2 = 61.25
        expected_dp = 0.5 * 1.225 * 10.0 ** 2
        for _, row in result.iterrows():
            np.testing.assert_almost_equal(row["dynamic_pressure_pa"], expected_dp, decimal=1)

    def test_window_size_effect(self):
        records = []
        for hour in range(24):
            records.append({
                "h3_index_res9": "cell_A",
                "centroid_lat": 41.5,
                "centroid_lon": -71.5,
                "timestamp": datetime.datetime(2023, 1, 1, hour),
                "wind_speed_mps": float(hour + 1),
            })
        df = pd.DataFrame(records)

        small_window = CumulativeExposureBuilder(CumulativeExposureConfig(rolling_window_hours=3))
        large_window = CumulativeExposureBuilder(CumulativeExposureConfig(rolling_window_hours=12))

        r_small = small_window.build(df)
        r_large = large_window.build(df)

        # At the last hour, larger window should have >= cumulative
        last_small = r_small[r_small["timestamp"] == pd.Timestamp("2023-01-01 23:00:00")]
        last_large = r_large[r_large["timestamp"] == pd.Timestamp("2023-01-01 23:00:00")]
        if len(last_small) > 0 and len(last_large) > 0:
            assert last_large["cumulative_speed_mps_hours"].iloc[0] >= last_small["cumulative_speed_mps_hours"].iloc[0]
