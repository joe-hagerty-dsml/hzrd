"""Shared test fixtures and configuration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from hazard_platform.config.models import (
    BoundingBox,
    CanonicalGridConfig,
    CoastalExposureConfig,
    CoastMockConfig,
    CumulativeExposureConfig,
    DomainConfig,
    ForecastConfig,
    GustFactorsConfig,
    LandcoverMockConfig,
    MarineMockConfig,
    MockConfig,
    RoughnessClassConfig,
    RoughnessConfig,
    SmoothingConfig,
    SoilsMockConfig,
    TemporalClimatologyConfig,
    TerrainMockConfig,
    WindMockConfig,
    WindQualityConfig,
    WindSupportConfig,
)


@pytest.fixture
def ri_bbox() -> BoundingBox:
    """Rhode Island bounding box."""
    return BoundingBox(
        min_lon=-71.907, max_lon=-71.120,
        min_lat=41.095, max_lat=42.019,
    )


@pytest.fixture
def ri_domain_config(ri_bbox: BoundingBox) -> DomainConfig:
    """Rhode Island domain configuration for testing."""
    return DomainConfig(
        name="rhode_island_test",
        state_fips="44",
        bounding_box=ri_bbox,
        storage_crs="EPSG:4326",
        computation_crs="EPSG:32619",
        h3_resolution=9,
        h3_parent_resolutions=[7, 8],
        coastline_buffer_km=5.0,
        mock=MockConfig(
            seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0, 247), mean_elevation_m=61),
            soils=SoilsMockConfig(
                dominant_textures=["sandy_loam", "loam", "silt_loam", "clay_loam"],
                drainage_classes=["well_drained", "moderately_well", "somewhat_poorly", "poorly"],
            ),
            landcover=LandcoverMockConfig(
                nlcd_classes=[11, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 82, 90, 95],
            ),
            coast=CoastMockConfig(max_distance_km=50.0),
            marine=MarineMockConfig(
                wave_height_range_m=(0.2, 3.5),
                surge_height_range_m=(0.0, 2.5),
            ),
            wind=WindMockConfig(
                speed_range_mps=(0.5, 45.0),
                dominant_direction_deg=225,
                direction_spread_deg=90,
                seasonal_amplitude=0.4,
            ),
        ),
    )


@pytest.fixture
def small_domain_config() -> DomainConfig:
    """Small domain configuration for fast tests."""
    return DomainConfig(
        name="test_small",
        state_fips="44",
        bounding_box=BoundingBox(
            min_lon=-71.5, max_lon=-71.4,
            min_lat=41.7, max_lat=41.8,
        ),
        storage_crs="EPSG:4326",
        computation_crs="EPSG:32619",
        h3_resolution=7,
        h3_parent_resolutions=[5, 6],
        coastline_buffer_km=5.0,
        mock=MockConfig(
            seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0, 100), mean_elevation_m=40),
            soils=SoilsMockConfig(
                dominant_textures=["sandy_loam", "loam"],
                drainage_classes=["well_drained", "poorly"],
            ),
            landcover=LandcoverMockConfig(nlcd_classes=[21, 41, 42]),
            coast=CoastMockConfig(max_distance_km=30.0),
            marine=MarineMockConfig(
                wave_height_range_m=(0.5, 2.0),
                surge_height_range_m=(0.0, 1.0),
            ),
            wind=WindMockConfig(
                speed_range_mps=(0.5, 30.0),
                dominant_direction_deg=225,
                direction_spread_deg=90,
                seasonal_amplitude=0.4,
            ),
        ),
    )


@pytest.fixture
def sample_grid(small_domain_config: DomainConfig) -> pd.DataFrame:
    """Small sample grid for testing mock generators."""
    from hazard_platform.spatial.domain import build_domain_grid

    return build_domain_grid(small_domain_config)


@pytest.fixture
def wind_support_config() -> WindSupportConfig:
    """Wind support configuration for testing."""
    return WindSupportConfig(
        canonical_grid=CanonicalGridConfig(fine_resolution=10, coarse_resolution=9),
        roughness=RoughnessConfig(
            nlcd_z0_mapping={
                11: 0.001, 21: 0.5, 22: 1.0, 23: 1.5, 24: 2.0,
                31: 0.005, 41: 1.0, 42: 1.2, 43: 1.1, 52: 0.3,
                71: 0.03, 82: 0.1, 90: 0.8, 95: 0.1,
            },
            roughness_classes=[
                RoughnessClassConfig(name="smooth", z0_min=0.0, z0_max=0.01),
                RoughnessClassConfig(name="open", z0_min=0.01, z0_max=0.1),
                RoughnessClassConfig(name="rough", z0_min=0.1, z0_max=0.5),
                RoughnessClassConfig(name="very_rough", z0_min=0.5, z0_max=1.0),
                RoughnessClassConfig(name="urban", z0_min=1.0, z0_max=3.0),
            ],
        ),
        coastal_exposure=CoastalExposureConfig(lambda_decay=0.1),
        gust_factors=GustFactorsConfig(),
        temporal_climatology=TemporalClimatologyConfig(),
        smoothing=SmoothingConfig(bandwidth_m=500.0),
        cumulative_exposure=CumulativeExposureConfig(rolling_window_hours=72),
        quality=WindQualityConfig(),
        forecast=ForecastConfig(),
    )


@pytest.fixture
def configs_dir() -> Path:
    """Path to the configs directory."""
    return Path(__file__).parent.parent / "configs"
