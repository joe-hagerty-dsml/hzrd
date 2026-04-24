"""Tests for the ice accretion support pipeline orchestrator."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.ice_support.config import IcingSupportConfig
from hazard_platform.features.ice_support.ice_support_builder import IceSupportPipeline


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


class TestIceSupportPipeline:
    def test_produces_all_tables(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))

        expected_keys = {
            "min_temperature", "max_temperature", "mean_temperature",
            "precipitation", "humidity_support", "min_humidity", "max_humidity",
            "specific_humidity", "wind_speed", "wind_direction", "gust_factor",
            "freezing_opportunity", "near_freezing_precipitation",
            "wetness_retention", "icing_efficiency", "precip_liquid_equivalent",
            "icing_favorability_baseline",
            "icing_climatology", "icing_percentiles", "freezing_baseline",
            "precipitation_phase_threshold", "icing_threshold",
        }
        assert expected_keys.issubset(set(tables.keys()))

    def test_tables_nonempty(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        for name, df in tables.items():
            assert len(df) > 0, f"Table {name} is empty"

    def test_freezing_opportunity_bounded(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        fo = tables["freezing_opportunity"]["freezing_opportunity"]
        assert (fo >= 0).all()
        assert (fo <= 1).all()

    def test_icing_efficiency_bounded(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        eta = tables["icing_efficiency"]["icing_efficiency"]
        assert (eta >= 0).all()
        assert (eta <= 1).all()

    def test_icing_baseline_bounded(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        bl = tables["icing_favorability_baseline"]["icing_baseline_index"]
        assert (bl >= 0).all()
        assert (bl <= 1).all()

    def test_precipitation_nonneg(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        assert (tables["precipitation"]["precipitation_mm"] >= 0).all()

    def test_phase_fractions_sum_one(self, domain_config, small_grid):
        pipeline = IceSupportPipeline(domain_config, IcingSupportConfig())
        tables = pipeline.run(small_grid, datetime.date(2020, 1, 1), datetime.date(2020, 1, 5))
        ple = tables["precip_liquid_equivalent"]
        total = ple["rain_fraction"] + ple["snow_fraction"]
        # rain + snow should sum to ~1.0 (freezing_rain is subset of rain, not additive)
        assert ((total - 1.0).abs() < 0.01).all()
