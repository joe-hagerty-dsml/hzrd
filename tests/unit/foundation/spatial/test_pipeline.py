"""Tests for SpatialFrameworkPipeline (Phase 5a)."""

from __future__ import annotations

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Polygon

from hazard_platform.foundation.spatial import SpatialFrameworkPipeline


def _grid_frame() -> pd.DataFrame:
    rows = []
    for r in range(3):
        for c in range(3):
            rows.append(
                {
                    "grid_cell_id": f"g_{r}_{c}",
                    "grid_row": r,
                    "grid_col": c,
                    "centroid_lat": 41.5 + 0.04 * r,
                    "centroid_lon": -71.5 + 0.04 * c,
                }
            )
    return pd.DataFrame(rows)


def _hex_frame_around(center_lat, center_lon, k) -> pd.DataFrame:
    center = h3.latlng_to_cell(center_lat, center_lon, 9)
    cells = list(h3.grid_disk(center, k))
    lats, lons = zip(*[h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame(
        {"h3_index_res9": cells, "centroid_lat": lats, "centroid_lon": lons}
    )


@pytest.mark.unit
def test_pipeline_returns_grid_canonical_table_with_envelope() -> None:
    pipe = SpatialFrameworkPipeline()
    out = pipe.run(_grid_frame())
    assert "spatial_canonical_grid" in out
    table = out["spatial_canonical_grid"]
    assert len(table) == 9
    # Envelope columns from canonical_metadata_columns:
    for col in ("run_id", "model_version", "processing_timestamp", "canonical_crs"):
        assert col in table.columns
    assert (table["grid_resolution_m"] == 4000).all()


@pytest.mark.unit
def test_pipeline_emits_grid_neighbor_table_with_normalized_weights() -> None:
    pipe = SpatialFrameworkPipeline()
    out = pipe.run(_grid_frame())
    edges = out["spatial_neighbor_graph_grid"]
    assert "neighbor_grid_cell_id" in edges.columns
    sums = edges.groupby("grid_cell_id")["edge_weight"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)


@pytest.mark.unit
def test_pipeline_with_hex_emits_canonical_and_neighbor_tables() -> None:
    pipe = SpatialFrameworkPipeline()
    hex_df = _hex_frame_around(41.5, -71.5, k=1)
    out = pipe.run(_grid_frame(), hex_df=hex_df)
    assert "spatial_canonical_hex" in out
    assert "spatial_neighbor_graph_hex" in out
    assert (out["spatial_canonical_hex"]["h3_resolution"] == 9).all()


@pytest.mark.unit
def test_pipeline_emits_polygon_membership_table_for_state_kind() -> None:
    pipe = SpatialFrameworkPipeline()
    grid = _grid_frame()
    poly = Polygon(
        [(-71.55, 41.45), (-71.45, 41.45), (-71.45, 41.55), (-71.55, 41.55)]
    )
    polys = gpd.GeoDataFrame(
        {"state_fips": ["44"]}, geometry=[poly], crs="EPSG:4326",
    )
    out = pipe.run(grid, polygon_inputs={"state": (polys, "state_fips")})
    assert "spatial_state_membership" in out
    table = out["spatial_state_membership"]
    assert "state_fips" in table.columns
    assert (table["state_fips"] == "44").all()
    # Overlay index should also reflect the membership.
    assert "spatial_polygon_overlay_index" in out


@pytest.mark.unit
def test_pipeline_emits_distance_to_coast_table() -> None:
    pipe = SpatialFrameworkPipeline()
    grid = _grid_frame()
    coast = gpd.GeoDataFrame(
        geometry=[LineString([(-71.0, 41.0), (-71.0, 42.0)])],
        crs="EPSG:4326",
    )
    out = pipe.run(grid, feature_inputs={"coast": coast})
    assert "spatial_distance_to_coast" in out
    table = out["spatial_distance_to_coast"]
    assert (table["distance_to_coast_m"] > 0).all()


@pytest.mark.unit
def test_pipeline_emits_quality_summary_with_single_row() -> None:
    pipe = SpatialFrameworkPipeline()
    out = pipe.run(_grid_frame())
    table = out["spatial_geometry_quality_summary"]
    assert len(table) == 1
    assert table["invalid_geometry_count"].iloc[0] == 0
    assert table["repair_method"].iloc[0] == "shapely.make_valid"


@pytest.mark.unit
def test_pipeline_run_id_stable_across_tables() -> None:
    pipe = SpatialFrameworkPipeline()
    out = pipe.run(_grid_frame())
    run_ids = {df["run_id"].iloc[0] for df in out.values() if len(df) > 0}
    assert len(run_ids) == 1
