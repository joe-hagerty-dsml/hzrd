"""Tests for spatial utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.config.models import BoundingBox
from hazard_platform.spatial.crs import transform_coords, validate_crs
from hazard_platform.spatial.h3_utils import (
    generate_h3_cells,
    h3_cell_area_km2,
    lat_lon_to_h3,
)
from hazard_platform.spatial.harmonize import aggregate_to_h3, snap_points_to_h3


class TestH3Utils:
    def test_generate_h3_cells(self, ri_bbox):
        cells = generate_h3_cells(ri_bbox, resolution=7)
        assert len(cells) > 0
        assert "h3_index" in cells.columns
        assert "centroid_lat" in cells.columns
        assert "centroid_lon" in cells.columns

    def test_cells_within_bbox(self, ri_bbox):
        cells = generate_h3_cells(ri_bbox, resolution=7)
        assert cells["centroid_lat"].min() >= ri_bbox.min_lat - 0.1
        assert cells["centroid_lat"].max() <= ri_bbox.max_lat + 0.1

    def test_lat_lon_to_h3(self):
        idx = lat_lon_to_h3(41.5, -71.5, 9)
        assert isinstance(idx, str)
        assert len(idx) > 0

    def test_h3_cell_area(self):
        area = h3_cell_area_km2(9)
        assert 0.1 < area < 0.2

    def test_higher_resolution_more_cells(self, ri_bbox):
        cells_7 = generate_h3_cells(ri_bbox, resolution=7)
        cells_5 = generate_h3_cells(ri_bbox, resolution=5)
        assert len(cells_7) > len(cells_5)


class TestBuildDomainGrid:
    def test_build_grid(self, small_domain_config):
        from hazard_platform.spatial.domain import build_domain_grid

        grid = build_domain_grid(small_domain_config)
        assert len(grid) > 0
        assert "h3_index_res9" in grid.columns
        assert "h3_res5" in grid.columns
        assert "h3_res6" in grid.columns

    def test_grid_has_centroids(self, small_domain_config):
        from hazard_platform.spatial.domain import build_domain_grid

        grid = build_domain_grid(small_domain_config)
        assert "centroid_lat" in grid.columns
        assert "centroid_lon" in grid.columns
        assert grid["centroid_lat"].notna().all()


class TestCRS:
    def test_validate_crs(self):
        crs = validate_crs("EPSG:4326")
        assert crs.to_epsg() == 4326

    def test_transform_coords(self):
        lons = np.array([-71.5])
        lats = np.array([41.5])
        x, y = transform_coords(lons, lats, "EPSG:4326", "EPSG:32619")
        assert x[0] != lons[0]


class TestSnapPoints:
    def test_snap_points(self):
        df = pd.DataFrame({
            "latitude": [41.5, 41.6, 41.7],
            "longitude": [-71.5, -71.4, -71.3],
            "value": [1.0, 2.0, 3.0],
        })
        result = snap_points_to_h3(df, resolution=9)
        assert "h3_index_res9" in result.columns
        assert "latitude" not in result.columns
        assert "value" in result.columns

    def test_aggregate_to_h3(self):
        df = pd.DataFrame({
            "h3_index_res9": ["abc", "abc", "def"],
            "centroid_lat": [41.5, 41.5, 41.6],
            "centroid_lon": [-71.5, -71.5, -71.4],
            "value": [1.0, 3.0, 5.0],
        })
        result = aggregate_to_h3(df, value_cols=["value"], agg_func="mean")
        assert len(result) == 2
