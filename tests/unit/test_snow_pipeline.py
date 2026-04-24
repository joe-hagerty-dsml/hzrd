"""Tests for the snow support pipeline orchestrator."""

from __future__ import annotations

import datetime
import pandas as pd
import pytest

from hazard_platform.features.snow_support.config import SnowSupportConfig
from hazard_platform.features.snow_support.snow_support_builder import SnowSupportPipeline


@pytest.fixture
def domain_config():
    from hazard_platform.config.models import (
        BoundingBox, CoastMockConfig, DomainConfig, LandcoverMockConfig,
        MarineMockConfig, MockConfig, SoilsMockConfig, TerrainMockConfig,
    )
    return DomainConfig(
        name="rhode_island", state_fips="44",
        bounding_box=BoundingBox(min_lon=-71.9, max_lon=-71.1, min_lat=41.1, max_lat=42.0),
        mock=MockConfig(seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0,250), mean_elevation_m=60),
            soils=SoilsMockConfig(dominant_textures=["loam"], drainage_classes=["well_drained"]),
            landcover=LandcoverMockConfig(nlcd_classes=[11,21,41]),
            coast=CoastMockConfig(max_distance_km=60),
            marine=MarineMockConfig(wave_height_range_m=(0,3), surge_height_range_m=(0,2)),
        ),
    )


@pytest.fixture
def small_grid():
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
        "centroid_lat": [41.7, 41.75], "centroid_lon": [-71.4, -71.3],
    })


class TestSnowSupportPipeline:
    def test_produces_all_tables(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        expected = {
            "min_temperature", "max_temperature", "mean_temperature",
            "precipitation", "humidity_support", "specific_humidity",
            "wind_speed", "wind_direction", "radiation",
            "wet_snow_temperature_support", "precip_phase_support",
            "wet_snow_precip_support", "snow_sticking_efficiency_support",
            "snow_wetness_retention_support", "radial_snow_baseline_support",
            "snow_density_support",
            "snow_climatology", "snow_percentiles", "snow_threshold_support",
        }
        assert expected.issubset(set(tables.keys()))

    def test_tables_nonempty(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        for name, df in tables.items():
            assert len(df) > 0, f"Table {name} is empty"

    def test_wet_band_bounded(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        wb = tables["wet_snow_temperature_support"]["wet_snow_temp_band"]
        assert (wb >= 0).all() and (wb <= 1).all()

    def test_sticking_bounded(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        assert (tables["snow_sticking_efficiency_support"]["sticking_efficiency"] >= 0).all()
        assert (tables["snow_sticking_efficiency_support"]["sticking_efficiency"] <= 1).all()

    def test_baseline_bounded(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        bl = tables["radial_snow_baseline_support"]["radial_snow_baseline"]
        assert (bl >= 0).all() and (bl <= 1).all()

    def test_phase_fractions_sum_one(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        pp = tables["precip_phase_support"]
        total = pp["rain_fraction"] + pp["snow_fraction"]
        assert ((total - 1.0).abs() < 0.01).all()

    def test_snow_density_bounded(self, domain_config, small_grid):
        tables = SnowSupportPipeline(domain_config, SnowSupportConfig()).run(
            small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        d = tables["snow_density_support"]["snow_density_kg_m3"]
        assert (d >= 50).all() and (d <= 400).all()
