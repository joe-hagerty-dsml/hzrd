"""Tests for corrosion mock data generators."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.corrosion_support.config import CorrosionMockConfig
from hazard_platform.features.corrosion_support.corrosion_mock_generator import (
    generate_mock_chloride_deposition,
    generate_mock_coastal_layers,
    generate_mock_humidity,
    generate_mock_precipitation,
    generate_mock_radiation,
    generate_mock_sulfur_deposition,
    generate_mock_temperature,
)


@pytest.fixture
def mock_cfg():
    return CorrosionMockConfig(seed=42)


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
            landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41, 42, 43]),
            coast=CoastMockConfig(max_distance_km=60),
            marine=MarineMockConfig(wave_height_range_m=(0, 3), surge_height_range_m=(0, 2)),
        ),
    )


class TestChlorideDeposition:
    def test_output_keys(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_chloride_deposition(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert set(result.keys()) == {"dry", "wet", "total", "concentration"}

    def test_nonneg_values(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_chloride_deposition(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert (result["dry"]["chloride_dry_mg_m2_day"] >= 0).all()
        assert (result["wet"]["chloride_wet_mg_m2_day"] >= 0).all()
        assert (result["total"]["chloride_total_mg_m2_day"] >= 0).all()
        assert (result["concentration"]["chloride_concentration_mg_l"] >= 0).all()

    def test_total_equals_dry_plus_wet(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_chloride_deposition(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        np.testing.assert_allclose(
            result["total"]["chloride_total_mg_m2_day"].values,
            result["dry"]["chloride_dry_mg_m2_day"].values
            + result["wet"]["chloride_wet_mg_m2_day"].values,
            atol=0.01,
        )

    def test_row_count(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_chloride_deposition(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        expected = 3 * 3  # 3 cells * 3 days
        assert len(result["dry"]) == expected


class TestSulfurDeposition:
    def test_output_keys(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_sulfur_deposition(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert set(result.keys()) == {"dry", "wet"}

    def test_nonneg(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_sulfur_deposition(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert (result["dry"]["sulfur_dry_mg_m2_day"] >= 0).all()
        assert (result["wet"]["sulfur_nitrogen_wet_mg_m2_day"] >= 0).all()


class TestHumidity:
    def test_output_keys(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_humidity(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert set(result.keys()) == {"support", "min", "max", "specific"}

    def test_min_max_ordering(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_humidity(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        df = result["support"]
        assert (df["relative_humidity_min_pct"] <= df["relative_humidity_max_pct"]).all()

    def test_specific_humidity_positive(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_humidity(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert (result["specific"]["specific_humidity_g_kg"] > 0).all()


class TestPrecipitation:
    def test_nonneg(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_precipitation(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert (result["precipitation_mm"] >= 0).all()


class TestTemperature:
    def test_min_max_ordering(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_temperature(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert (result["temperature_min_c"] <= result["temperature_max_c"]).all()


class TestRadiation:
    def test_nonneg(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_radiation(
            small_grid, domain_config, mock_cfg,
            start_date=datetime.date(2020, 1, 1),
            end_date=datetime.date(2020, 1, 3),
        )
        assert (result["radiation_wm2"] >= 0).all()


class TestCoastalLayers:
    def test_output_keys(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_coastal_layers(small_grid, domain_config, mock_cfg)
        expected_keys = {"distance_to_coast", "marine_exposure", "salt_spray", "open_water_adjacency"}
        assert set(result.keys()) == expected_keys

    def test_distance_positive(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_coastal_layers(small_grid, domain_config, mock_cfg)
        assert (result["distance_to_coast"]["distance_to_coast_km"] > 0).all()

    def test_exposure_bounded(self, small_grid, domain_config, mock_cfg):
        result = generate_mock_coastal_layers(small_grid, domain_config, mock_cfg)
        assert (result["marine_exposure"]["marine_exposure_index"] >= 0).all()
        assert (result["marine_exposure"]["marine_exposure_index"] <= 1).all()
        assert (result["salt_spray"]["salt_spray_index"] >= 0).all()
        assert (result["salt_spray"]["salt_spray_index"] <= 1).all()

    def test_reproducible(self, small_grid, domain_config, mock_cfg):
        r1 = generate_mock_coastal_layers(small_grid, domain_config, mock_cfg)
        r2 = generate_mock_coastal_layers(small_grid, domain_config, mock_cfg)
        pd.testing.assert_frame_equal(
            r1["distance_to_coast"], r2["distance_to_coast"],
        )
