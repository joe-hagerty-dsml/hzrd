"""Tests for the corrosion support pipeline orchestrator."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    CorrosionSupportConfig,
)
from hazard_platform.features.corrosion_support.corrosion_support_builder import (
    CorrosionSupportPipeline,
)


@pytest.fixture
def domain_config():
    from hazard_platform.config.models import (
        BoundingBox,
        CoastMockConfig,
        DomainConfig,
        LandcoverMockConfig,
        MarineMockConfig,
        MockConfig,
        SoilsMockConfig,
        TerrainMockConfig,
    )
    return DomainConfig(
        name="rhode_island",
        state_fips="44",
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
    return CorrosionSupportConfig()


@pytest.fixture
def mappings_config():
    return ChemistryMappingsConfig()


class TestCorrosionSupportPipeline:
    def test_pipeline_produces_all_tables(
        self, domain_config, small_grid, support_config, mappings_config,
    ):
        pipeline = CorrosionSupportPipeline(
            domain_config, support_config, mappings_config,
        )
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )

        # Chemistry / deposition
        assert "chloride_dry_deposition" in tables
        assert "chloride_wet_deposition" in tables
        assert "chloride_total_deposition" in tables
        assert "chloride_concentration" in tables
        assert "sulfur_dioxide_dry_deposition" in tables
        assert "sulfur_nitrogen_wet_deposition" in tables

        # Meteorological
        assert "humidity_support" in tables
        assert "min_humidity" in tables
        assert "max_humidity" in tables
        assert "specific_humidity" in tables
        assert "precipitation" in tables
        assert "temperature" in tables
        assert "radiation" in tables

        # Coastal
        assert "distance_to_coast" in tables
        assert "marine_exposure_support" in tables
        assert "salt_spray_support" in tables
        assert "open_water_adjacency" in tables

        # Derived
        assert "chloride_loading_index" in tables
        assert "sulfur_loading_index" in tables
        assert "time_of_wetness_support" in tables
        assert "wet_dry_cycle_support" in tables
        assert "marine_chloride_support" in tables
        assert "corrosion_potential_baseline" in tables

        # Climatology
        assert "chloride_climatology" in tables
        assert "sulfur_climatology" in tables
        assert "wetness_climatology" in tables
        assert "corrosion_percentiles" in tables
        assert "corrosion_threshold_support" in tables

    def test_pipeline_tables_nonempty(
        self, domain_config, small_grid, support_config, mappings_config,
    ):
        pipeline = CorrosionSupportPipeline(
            domain_config, support_config, mappings_config,
        )
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        for name, df in tables.items():
            assert len(df) > 0, f"Table {name} is empty"

    def test_corrosion_baseline_bounded(
        self, domain_config, small_grid, support_config, mappings_config,
    ):
        pipeline = CorrosionSupportPipeline(
            domain_config, support_config, mappings_config,
        )
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        baseline = tables["corrosion_potential_baseline"]
        assert (baseline["corrosion_baseline_index"] >= 0).all()
        assert (baseline["corrosion_baseline_index"] <= 1).all()

    def test_tow_bounded(
        self, domain_config, small_grid, support_config, mappings_config,
    ):
        pipeline = CorrosionSupportPipeline(
            domain_config, support_config, mappings_config,
        )
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        tow = tables["time_of_wetness_support"]
        assert (tow["tow_fraction"] >= 0).all()
        assert (tow["tow_fraction"] <= 1).all()

    def test_threshold_support_has_all_regimes(
        self, domain_config, small_grid, support_config, mappings_config,
    ):
        pipeline = CorrosionSupportPipeline(
            domain_config, support_config, mappings_config,
        )
        tables = pipeline.run(
            small_grid,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 5),
        )
        thresholds = tables["corrosion_threshold_support"]
        assert set(thresholds["exposure_regime"]) == {"low", "moderate", "high", "severe"}
