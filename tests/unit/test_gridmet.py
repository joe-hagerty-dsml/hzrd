"""Tests for gridMET rectilinear grid generation and H3 crosswalk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.config.models import BoundingBox
from hazard_platform.spatial.gridmet import (
    GRIDMET_ORIGIN_LAT,
    GRIDMET_ORIGIN_LON,
    GRIDMET_RESOLUTION_DEG,
    assign_h3_to_gridmet,
    build_h3_to_gridmet_crosswalk,
    generate_gridmet_cells,
)


@pytest.fixture
def ri_bbox():
    return BoundingBox(
        min_lon=-71.907, max_lon=-71.120,
        min_lat=41.095, max_lat=42.019,
    )


class TestGenerateGridmetCells:
    def test_cells_generated(self, ri_bbox):
        cells = generate_gridmet_cells(ri_bbox)
        assert len(cells) > 0
        assert "grid_cell_id" in cells.columns
        assert "grid_center_lat" in cells.columns
        assert "grid_center_lon" in cells.columns

    def test_cell_id_format(self, ri_bbox):
        cells = generate_gridmet_cells(ri_bbox)
        for cell_id in cells["grid_cell_id"]:
            assert cell_id.startswith("g4k_")
            parts = cell_id.split("_")
            assert len(parts) == 3
            assert parts[1].lstrip("-").isdigit()
            assert parts[2].lstrip("-").isdigit()

    def test_cells_cover_bbox(self, ri_bbox):
        cells = generate_gridmet_cells(ri_bbox)
        assert cells["grid_center_lat"].min() <= ri_bbox.min_lat
        assert cells["grid_center_lat"].max() >= ri_bbox.max_lat
        assert cells["grid_center_lon"].min() <= ri_bbox.min_lon
        assert cells["grid_center_lon"].max() >= ri_bbox.max_lon

    def test_resolution_is_4km(self, ri_bbox):
        cells = generate_gridmet_cells(ri_bbox)
        unique_lats = sorted(cells["grid_center_lat"].unique())
        if len(unique_lats) > 1:
            lat_step = unique_lats[1] - unique_lats[0]
            assert abs(lat_step - GRIDMET_RESOLUTION_DEG) < 1e-6

    def test_unique_ids(self, ri_bbox):
        cells = generate_gridmet_cells(ri_bbox)
        assert cells["grid_cell_id"].nunique() == len(cells)

    def test_reasonable_cell_count_for_ri(self, ri_bbox):
        cells = generate_gridmet_cells(ri_bbox)
        # RI is ~37x60 miles ≈ 60x97 km. At 4km, expect ~15x24 = ~360 cells
        # With buffer, somewhat more
        assert 200 < len(cells) < 800


class TestAssignH3ToGridmet:
    def test_assignment_works(self):
        h3_grid = pd.DataFrame({
            "h3_index_res9": ["cell_a", "cell_b"],
            "centroid_lat": [41.5, 41.8],
            "centroid_lon": [-71.4, -71.2],
        })
        result = assign_h3_to_gridmet(h3_grid)
        assert len(result) == 2
        assert result.iloc[0].startswith("g4k_")
        assert result.iloc[1].startswith("g4k_")

    def test_nearby_cells_same_grid(self):
        # Two H3 cells very close together should map to same grid cell
        h3_grid = pd.DataFrame({
            "h3_index_res9": ["a", "b"],
            "centroid_lat": [41.500, 41.501],
            "centroid_lon": [-71.400, -71.401],
        })
        result = assign_h3_to_gridmet(h3_grid)
        assert result.iloc[0] == result.iloc[1]

    def test_distant_cells_different_grid(self):
        # Two H3 cells far apart should map to different grid cells
        h3_grid = pd.DataFrame({
            "h3_index_res9": ["a", "b"],
            "centroid_lat": [41.2, 41.9],
            "centroid_lon": [-71.8, -71.2],
        })
        result = assign_h3_to_gridmet(h3_grid)
        assert result.iloc[0] != result.iloc[1]

    def test_deterministic(self):
        h3_grid = pd.DataFrame({
            "h3_index_res9": ["cell_a"],
            "centroid_lat": [41.5],
            "centroid_lon": [-71.4],
        })
        r1 = assign_h3_to_gridmet(h3_grid)
        r2 = assign_h3_to_gridmet(h3_grid)
        assert r1.iloc[0] == r2.iloc[0]


class TestCrosswalk:
    def test_crosswalk_columns(self):
        h3_grid = pd.DataFrame({
            "h3_index_res9": ["cell_a", "cell_b"],
            "centroid_lat": [41.5, 41.8],
            "centroid_lon": [-71.4, -71.2],
        })
        xwalk = build_h3_to_gridmet_crosswalk(h3_grid)
        assert "h3_index_res9" in xwalk.columns
        assert "grid_cell_id" in xwalk.columns
        assert len(xwalk) == 2

    def test_many_h3_per_grid_cell(self):
        # Generate many H3 cells in a small area — they should map to few grid cells
        lats = np.linspace(41.50, 41.53, 20)
        lons = np.linspace(-71.40, -71.37, 20)
        lat_grid, lon_grid = np.meshgrid(lats, lons)
        h3_grid = pd.DataFrame({
            "h3_index_res9": [f"cell_{i}" for i in range(400)],
            "centroid_lat": lat_grid.ravel(),
            "centroid_lon": lon_grid.ravel(),
        })
        xwalk = build_h3_to_gridmet_crosswalk(h3_grid)
        n_grid_cells = xwalk["grid_cell_id"].nunique()
        # 0.03 degrees / (1/24 deg) ≈ 0.72 → 1-2 grid cells per axis
        assert n_grid_cells <= 4  # at most 2x2 grid cells
        assert n_grid_cells >= 1
