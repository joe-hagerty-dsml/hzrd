"""Tests for soil mock data generators."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.soil_support.config import SoilMockConfig
from hazard_platform.features.soil_support.soil_mock_generator import (
    generate_mock_precipitation,
    generate_mock_soil_properties,
    generate_mock_temperature,
    generate_mock_terrain_hydrology,
)


@pytest.fixture
def soil_mock_cfg():
    return SoilMockConfig()


class TestMockPrecipitation:
    def test_generates_rows(self, sample_grid, small_domain_config, soil_mock_cfg):
        df = generate_mock_precipitation(
            sample_grid, small_domain_config, soil_mock_cfg,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 3),
        )
        assert len(df) > 0
        assert "precipitation_mm" in df.columns
        assert "h3_index_res9" in df.columns

    def test_non_negative(self, sample_grid, small_domain_config, soil_mock_cfg):
        df = generate_mock_precipitation(
            sample_grid, small_domain_config, soil_mock_cfg,
            start_date=datetime.date(2023, 7, 1),
            end_date=datetime.date(2023, 7, 5),
        )
        assert (df["precipitation_mm"] >= 0).all()


class TestMockTemperature:
    def test_generates_three_columns(self, sample_grid, small_domain_config, soil_mock_cfg):
        df = generate_mock_temperature(
            sample_grid, small_domain_config, soil_mock_cfg,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 2),
        )
        assert "temperature_min_c" in df.columns
        assert "temperature_max_c" in df.columns
        assert "temperature_mean_c" in df.columns

    def test_min_le_mean_le_max(self, sample_grid, small_domain_config, soil_mock_cfg):
        df = generate_mock_temperature(
            sample_grid, small_domain_config, soil_mock_cfg,
            start_date=datetime.date(2023, 6, 1),
            end_date=datetime.date(2023, 6, 3),
        )
        assert (df["temperature_min_c"] <= df["temperature_mean_c"]).all()
        assert (df["temperature_mean_c"] <= df["temperature_max_c"]).all()


class TestMockSoilProperties:
    def test_all_tables_generated(self, sample_grid, small_domain_config, soil_mock_cfg):
        props = generate_mock_soil_properties(sample_grid, small_domain_config, soil_mock_cfg)
        expected_keys = [
            "hydrologic_group", "drainage_class", "permeability",
            "awc", "texture", "restrictive_depth", "wetness",
        ]
        for key in expected_keys:
            assert key in props, f"Missing table: {key}"
            assert len(props[key]) == len(sample_grid)

    def test_hsg_valid(self, sample_grid, small_domain_config, soil_mock_cfg):
        props = generate_mock_soil_properties(sample_grid, small_domain_config, soil_mock_cfg)
        valid = {"A", "B", "C", "D"}
        assert set(props["hydrologic_group"]["hydrologic_group"].unique()).issubset(valid)

    def test_awc_in_range(self, sample_grid, small_domain_config, soil_mock_cfg):
        props = generate_mock_soil_properties(sample_grid, small_domain_config, soil_mock_cfg)
        awc = props["awc"]["awc_cm_cm"]
        assert (awc >= 0.05).all()
        assert (awc <= 0.25).all()

    def test_particle_fractions_sum(self, sample_grid, small_domain_config, soil_mock_cfg):
        props = generate_mock_soil_properties(sample_grid, small_domain_config, soil_mock_cfg)
        tex = props["texture"]
        total = tex["clay_pct"] + tex["sand_pct"] + tex["silt_pct"]
        np.testing.assert_allclose(total, 100.0, atol=0.5)


class TestMockTerrainHydrology:
    def test_all_tables_generated(self, sample_grid, small_domain_config, soil_mock_cfg):
        hydro = generate_mock_terrain_hydrology(sample_grid, small_domain_config, soil_mock_cfg)
        assert "flow_accumulation" in hydro
        assert "twi" in hydro
        assert "relief_position" in hydro

    def test_twi_bounded(self, sample_grid, small_domain_config, soil_mock_cfg):
        hydro = generate_mock_terrain_hydrology(sample_grid, small_domain_config, soil_mock_cfg)
        assert (hydro["twi"]["twi"] >= 0).all()
        assert (hydro["twi"]["twi"] <= 25).all()

    def test_relief_position_bounded(self, sample_grid, small_domain_config, soil_mock_cfg):
        hydro = generate_mock_terrain_hydrology(sample_grid, small_domain_config, soil_mock_cfg)
        rp = hydro["relief_position"]["relief_position"]
        assert (rp >= 0).all()
        assert (rp <= 1).all()
