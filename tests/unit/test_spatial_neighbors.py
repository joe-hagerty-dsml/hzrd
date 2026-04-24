"""Tests for H3 neighbor functions."""

from __future__ import annotations

import pytest

from hazard_platform.spatial.h3_utils import (
    build_neighbor_table,
    get_h3_neighbors,
    lat_lon_to_h3,
)


class TestH3Neighbors:
    def test_get_h3_neighbors_count(self):
        idx = lat_lon_to_h3(41.5, -71.5, 9)
        neighbors = get_h3_neighbors(idx)
        assert len(neighbors) == 6  # hexagons have 6 neighbors

    def test_center_not_in_neighbors(self):
        idx = lat_lon_to_h3(41.5, -71.5, 9)
        neighbors = get_h3_neighbors(idx)
        assert idx not in neighbors

    def test_build_neighbor_table(self):
        center = lat_lon_to_h3(41.5, -71.5, 7)
        neighbors = get_h3_neighbors(center)
        cells = [center] + neighbors
        table = build_neighbor_table(cells, computation_crs="EPSG:32619")
        assert "h3_index" in table.columns
        assert "neighbor_index" in table.columns
        assert "distance_m" in table.columns
        assert "weight" in table.columns
        assert len(table) > 0

    def test_neighbor_distances_positive(self):
        idx = lat_lon_to_h3(41.5, -71.5, 7)
        neighbors = get_h3_neighbors(idx)
        cells = [idx] + neighbors
        table = build_neighbor_table(cells, computation_crs="EPSG:32619")
        assert (table["distance_m"] > 0).all()

    def test_weights_sum_close_to_one(self):
        idx = lat_lon_to_h3(41.5, -71.5, 7)
        neighbors = get_h3_neighbors(idx)
        cells = [idx] + neighbors
        table = build_neighbor_table(cells, computation_crs="EPSG:32619")
        # Weights per cell should sum to ~1.0
        for cell in cells:
            cell_weights = table[table["h3_index"] == cell]["weight"]
            if len(cell_weights) > 0:
                assert abs(cell_weights.sum() - 1.0) < 0.01
