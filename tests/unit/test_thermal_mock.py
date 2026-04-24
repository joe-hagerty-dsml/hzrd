"""Tests for thermal mock data generators."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.thermal_support.config import ThermalMockConfig
from hazard_platform.features.thermal_support.thermal_mock_generator import (
    generate_mock_humidity,
    generate_mock_radiation,
    generate_mock_temperature,
    generate_mock_vpd,
)


@pytest.fixture
def mock_cfg():
    return ThermalMockConfig(seed=42)


@pytest.fixture
def small_grid():
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff", "892a100d00bffff"],
        "centroid_lat": [41.7, 41.75, 41.8],
        "centroid_lon": [-71.4, -71.35, -71.3],
    })


@pytest.fixture
def domain_config():
    from hazard_platform.config.models import (
        BoundingBox, CoastMockConfig, DomainConfig, LandcoverMockConfig,
        MarineMockConfig, MockConfig, SoilsMockConfig, TerrainMockConfig,
    )
    return DomainConfig(
        name="rhode_island", state_fips="44",
        bounding_box=BoundingBox(min_lon=-71.9, max_lon=-71.1, min_lat=41.1, max_lat=42.0),
        mock=MockConfig(
            seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0, 250), mean_elevation_m=60),
            soils=SoilsMockConfig(dominant_textures=["loam"], drainage_classes=["well_drained"]),
            landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41]),
            coast=CoastMockConfig(max_distance_km=60),
            marine=MarineMockConfig(wave_height_range_m=(0, 3), surge_height_range_m=(0, 2)),
        ),
    )


class TestTemperature:
    def test_output_keys(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_temperature(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        assert set(result.keys()) == {"min", "max", "mean"}

    def test_tmin_leq_tmax(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_temperature(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        merged = result["min"].merge(result["max"], on=["h3_index_res9", "date"])
        assert (merged["temperature_min_c"] <= merged["temperature_max_c"]).all()

    def test_row_count(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_temperature(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        assert len(result["min"]) == 9  # 3 cells * 3 days


class TestRadiation:
    def test_nonneg(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_radiation(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        assert (result["radiation_wm2"] >= 0).all()


class TestHumidity:
    def test_output_keys(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_humidity(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        assert set(result.keys()) == {"support", "min", "max"}

    def test_min_max_ordering(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_humidity(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        df = result["support"]
        assert (df["relative_humidity_min_pct"] <= df["relative_humidity_max_pct"]).all()


class TestVPD:
    def test_nonneg(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_vpd(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2020, 1, 3),
        )
        assert (result["vpd_kpa"] >= 0).all()
