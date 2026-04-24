"""Tests for mock data generators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.mock.coast import generate_mock_coast
from hazard_platform.mock.landcover import generate_mock_landcover
from hazard_platform.mock.soils import generate_mock_soils
from hazard_platform.mock.terrain import generate_mock_terrain


class TestMockTerrain:
    def test_generates_correct_columns(self, sample_grid, small_domain_config):
        df = generate_mock_terrain(sample_grid, small_domain_config)
        assert set(df.columns) == {
            "latitude", "longitude", "elevation_m", "slope_deg", "aspect_deg"
        }

    def test_row_count_matches_grid(self, sample_grid, small_domain_config):
        df = generate_mock_terrain(sample_grid, small_domain_config)
        assert len(df) == len(sample_grid)

    def test_elevation_in_range(self, sample_grid, small_domain_config):
        df = generate_mock_terrain(sample_grid, small_domain_config)
        lo, hi = small_domain_config.mock.terrain.elevation_range_m
        assert df["elevation_m"].min() >= lo
        assert df["elevation_m"].max() <= hi

    def test_slope_non_negative(self, sample_grid, small_domain_config):
        df = generate_mock_terrain(sample_grid, small_domain_config)
        assert (df["slope_deg"] >= 0).all()

    def test_aspect_range(self, sample_grid, small_domain_config):
        df = generate_mock_terrain(sample_grid, small_domain_config)
        assert (df["aspect_deg"] >= 0).all()
        assert (df["aspect_deg"] <= 360).all()

    def test_reproducible(self, sample_grid, small_domain_config):
        df1 = generate_mock_terrain(sample_grid, small_domain_config)
        df2 = generate_mock_terrain(sample_grid, small_domain_config)
        pd.testing.assert_frame_equal(df1, df2)


class TestMockSoils:
    def test_generates_correct_columns(self, sample_grid, small_domain_config):
        df = generate_mock_soils(sample_grid, small_domain_config)
        expected = {
            "latitude", "longitude", "mukey", "texture_class", "drainage_class",
            "ksat_um_per_s", "depth_cm", "clay_pct", "sand_pct", "silt_pct",
            "organic_matter_pct",
        }
        assert set(df.columns) == expected

    def test_particle_fractions_sum_to_100(self, sample_grid, small_domain_config):
        df = generate_mock_soils(sample_grid, small_domain_config)
        total = df["clay_pct"] + df["sand_pct"] + df["silt_pct"]
        np.testing.assert_allclose(total, 100.0, atol=0.5)

    def test_texture_classes_valid(self, sample_grid, small_domain_config):
        df = generate_mock_soils(sample_grid, small_domain_config)
        valid_textures = set(small_domain_config.mock.soils.dominant_textures)
        assert set(df["texture_class"].unique()).issubset(valid_textures)

    def test_ksat_positive(self, sample_grid, small_domain_config):
        df = generate_mock_soils(sample_grid, small_domain_config)
        assert (df["ksat_um_per_s"] > 0).all()


class TestMockLandcover:
    def test_generates_correct_columns(self, sample_grid, small_domain_config):
        df = generate_mock_landcover(sample_grid, small_domain_config)
        expected = {
            "latitude", "longitude", "nlcd_class", "canopy_height_m",
            "canopy_cover_pct", "vegetation_density",
        }
        assert set(df.columns) == expected

    def test_nlcd_classes_valid(self, sample_grid, small_domain_config):
        df = generate_mock_landcover(sample_grid, small_domain_config)
        valid_classes = set(small_domain_config.mock.landcover.nlcd_classes)
        assert set(df["nlcd_class"].unique()).issubset(valid_classes)

    def test_vegetation_density_bounded(self, sample_grid, small_domain_config):
        df = generate_mock_landcover(sample_grid, small_domain_config)
        assert (df["vegetation_density"] >= 0).all()
        assert (df["vegetation_density"] <= 1).all()


class TestMockCoast:
    def test_generates_correct_columns(self, sample_grid, small_domain_config):
        df = generate_mock_coast(sample_grid, small_domain_config)
        expected = {
            "latitude", "longitude", "distance_to_coast_km",
            "nearest_coast_bearing_deg", "coastal_exposure_index",
        }
        assert set(df.columns) == expected

    def test_distance_non_negative(self, sample_grid, small_domain_config):
        df = generate_mock_coast(sample_grid, small_domain_config)
        assert (df["distance_to_coast_km"] >= 0).all()

    def test_bearing_range(self, sample_grid, small_domain_config):
        df = generate_mock_coast(sample_grid, small_domain_config)
        assert (df["nearest_coast_bearing_deg"] >= 0).all()
        assert (df["nearest_coast_bearing_deg"] <= 360).all()

    def test_exposure_bounded(self, sample_grid, small_domain_config):
        df = generate_mock_coast(sample_grid, small_domain_config)
        assert (df["coastal_exposure_index"] >= 0).all()
        assert (df["coastal_exposure_index"] <= 1).all()
