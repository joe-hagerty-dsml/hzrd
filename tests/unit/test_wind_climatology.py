"""Tests for wind climatology builder."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.config.models import TemporalClimatologyConfig
from hazard_platform.etl.silver.wind_derivatives import WindClimatologyBuilder


class TestWindClimatology:
    @pytest.fixture
    def wind_data(self):
        """Create synthetic wind data for 2 cells over 1 year."""
        records = []
        for month in range(1, 13):
            for day in [1, 15]:
                for hour in [0, 12]:
                    for cell in ["cell_A", "cell_B"]:
                        base_speed = 5.0 + 3.0 * np.cos(2 * np.pi * (month - 1) / 12)
                        records.append({
                            "h3_index_res9": cell,
                            "centroid_lat": 41.5,
                            "centroid_lon": -71.5,
                            "timestamp": datetime.datetime(2023, month, day, hour),
                            "wind_speed_mps": round(base_speed + np.random.uniform(-1, 1), 2),
                            "wind_direction_deg": round(225 + np.random.uniform(-30, 30), 1),
                        })
        return pd.DataFrame(records)

    def test_monthly_aggregation(self, wind_data, wind_support_config):
        builder = WindClimatologyBuilder(wind_support_config.temporal_climatology)
        result = builder.build(wind_data)
        monthly = result[result["period_type"] == "monthly"]
        # 2 cells * 12 months = 24 monthly records
        assert len(monthly) == 24

    def test_seasonal_aggregation(self, wind_data, wind_support_config):
        builder = WindClimatologyBuilder(wind_support_config.temporal_climatology)
        result = builder.build(wind_data)
        seasonal = result[result["period_type"] == "seasonal"]
        # 2 cells * 4 seasons = 8 seasonal records
        assert len(seasonal) == 8

    def test_percentile_ordering(self, wind_data, wind_support_config):
        builder = WindClimatologyBuilder(wind_support_config.temporal_climatology)
        result = builder.build(wind_data)
        for _, row in result.iterrows():
            assert row["p50_speed_mps"] <= row["p75_speed_mps"]
            assert row["p75_speed_mps"] <= row["p90_speed_mps"]
            assert row["p90_speed_mps"] <= row["p95_speed_mps"]
            assert row["p95_speed_mps"] <= row["p99_speed_mps"]
