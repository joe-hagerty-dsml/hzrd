"""Tests for wind mock data generator."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.mock.wind import generate_mock_wind


class TestMockWind:
    def test_generates_correct_columns(self, sample_grid, small_domain_config):
        df = generate_mock_wind(
            sample_grid, small_domain_config,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 3),
        )
        expected = {
            "latitude", "longitude", "timestamp", "wind_speed_mps",
            "wind_direction_deg", "gust_speed_mps",
            "measurement_height_m", "station_id",
        }
        assert expected == set(df.columns)

    def test_row_count_positive(self, sample_grid, small_domain_config):
        df = generate_mock_wind(
            sample_grid, small_domain_config,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
        )
        assert len(df) > 0

    def test_speed_in_range(self, sample_grid, small_domain_config):
        df = generate_mock_wind(
            sample_grid, small_domain_config,
            start_date=datetime.date(2023, 7, 1),
            end_date=datetime.date(2023, 7, 3),
        )
        lo, hi = small_domain_config.mock.wind.speed_range_mps
        assert df["wind_speed_mps"].min() >= lo
        assert df["wind_speed_mps"].max() <= hi

    def test_direction_range(self, sample_grid, small_domain_config):
        df = generate_mock_wind(
            sample_grid, small_domain_config,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 5),
        )
        assert (df["wind_direction_deg"] >= 0).all()
        assert (df["wind_direction_deg"] < 360).all()

    def test_gust_ge_speed(self, sample_grid, small_domain_config):
        df = generate_mock_wind(
            sample_grid, small_domain_config,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 3),
        )
        assert (df["gust_speed_mps"] >= df["wind_speed_mps"]).all()

    def test_reproducible(self, sample_grid, small_domain_config):
        kwargs = dict(
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
        )
        df1 = generate_mock_wind(sample_grid, small_domain_config, **kwargs)
        df2 = generate_mock_wind(sample_grid, small_domain_config, **kwargs)
        pd.testing.assert_frame_equal(df1, df2)
