"""Tests for the thermal support pipeline orchestrator."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.thermal_support.config import ThermalSupportConfig
from hazard_platform.features.thermal_support.thermal_support_builder import (
    ThermalSupportPipeline,
)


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


@pytest.fixture
def small_grid():
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
        "centroid_lat": [41.7, 41.75],
        "centroid_lon": [-71.4, -71.3],
    })


@pytest.fixture
def support_config():
    return ThermalSupportConfig()


class TestThermalSupportPipeline:
    def test_pipeline_produces_all_tables(self, domain_config, small_grid, support_config):
        pipeline = ThermalSupportPipeline(domain_config, support_config)
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )

        # Temperature forcing
        assert "min_temperature" in tables
        assert "max_temperature" in tables
        assert "mean_temperature" in tables

        # Radiation / atmospheric
        assert "radiation" in tables
        assert "humidity_support" in tables
        assert "min_humidity" in tables
        assert "max_humidity" in tables
        assert "vpd" in tables

        # Derived thermal
        assert "diurnal_temperature_range" in tables
        assert "hot_day_threshold" in tables
        assert "freeze_threshold" in tables
        assert "thermal_cycle" in tables
        assert "heating_degree" in tables
        assert "cooling_degree" in tables
        assert "solar_thermal_loading" in tables
        assert "thermal_favorability_baseline" in tables

        # Climatology
        assert "temperature_climatology" in tables
        assert "temperature_percentiles" in tables
        assert "heat_threshold_baseline" in tables
        assert "cold_threshold_baseline" in tables
        assert "thermal_cycle_climatology" in tables

    def test_tables_nonempty(self, domain_config, small_grid, support_config):
        pipeline = ThermalSupportPipeline(domain_config, support_config)
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        for name, df in tables.items():
            assert len(df) > 0, f"Table {name} is empty"

    def test_diurnal_range_nonneg(self, domain_config, small_grid, support_config):
        pipeline = ThermalSupportPipeline(domain_config, support_config)
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        assert (tables["diurnal_temperature_range"]["diurnal_range_c"] >= 0).all()

    def test_degree_days_nonneg(self, domain_config, small_grid, support_config):
        pipeline = ThermalSupportPipeline(domain_config, support_config)
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        assert (tables["heating_degree"]["hdd"] >= 0).all()
        assert (tables["cooling_degree"]["cdd"] >= 0).all()

    def test_solar_loading_bounded(self, domain_config, small_grid, support_config):
        pipeline = ThermalSupportPipeline(domain_config, support_config)
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        sl = tables["solar_thermal_loading"]["solar_thermal_loading_index"]
        assert (sl >= 0).all()
        assert (sl <= 1).all()

    def test_thermal_favorability_bounded(self, domain_config, small_grid, support_config):
        pipeline = ThermalSupportPipeline(domain_config, support_config)
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        tf = tables["thermal_favorability_baseline"]["thermal_favorability_index"]
        assert (tf >= 0).all()
        assert (tf <= 1).all()
