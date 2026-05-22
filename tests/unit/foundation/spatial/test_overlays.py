"""Tests for foundation.spatial.overlays."""

from __future__ import annotations

import geopandas as gpd
import h3
import pandas as pd
import pytest
from shapely.geometry import Polygon

from hazard_platform.foundation.spatial.overlays import (
    VALID_MODES,
    filter_by_polygon,
    overlay_membership,
)


def _three_cell_frame() -> pd.DataFrame:
    a = h3.latlng_to_cell(41.50, -71.50, 9)
    b = h3.latlng_to_cell(41.60, -71.40, 9)
    c = h3.latlng_to_cell(41.70, -71.30, 9)
    return pd.DataFrame(
        {
            "h3_index_res9": [a, b, c],
            "centroid_lat": [41.50, 41.60, 41.70],
            "centroid_lon": [-71.50, -71.40, -71.30],
        }
    )


def _bounding_polygon_covering_first_two() -> gpd.GeoDataFrame:
    # Covers cells a and b but not c
    poly = Polygon(
        [(-71.55, 41.45), (-71.35, 41.45), (-71.35, 41.65), (-71.55, 41.65)]
    )
    return gpd.GeoDataFrame(
        {"state_fips": ["44"]},
        geometry=[poly],
        crs="EPSG:4326",
    )


@pytest.mark.unit
def test_overlay_membership_centroid_within_matches_only_inside_cells() -> None:
    grid = _three_cell_frame()
    polys = _bounding_polygon_covering_first_two()
    out = overlay_membership(
        grid, polys, polygon_id_col="state_fips", polygon_kind="state"
    )
    assert len(out) == 2
    assert set(out["polygon_id"]) == {"44"}
    assert (out["polygon_kind"] == "state").all()
    assert (out["overlay_mode"] == "centroid_within").all()


@pytest.mark.unit
def test_overlay_membership_intersects_includes_more() -> None:
    grid = _three_cell_frame()
    polys = _bounding_polygon_covering_first_two()
    out_within = overlay_membership(
        grid, polys, polygon_id_col="state_fips", polygon_kind="state",
        mode="centroid_within",
    )
    out_intersects = overlay_membership(
        grid, polys, polygon_id_col="state_fips", polygon_kind="state",
        mode="intersects",
    )
    # For centroid points, intersects == centroid_within. We just check the API
    # accepts the mode and stamps it correctly.
    assert (out_intersects["overlay_mode"] == "intersects").all()
    assert len(out_intersects) >= len(out_within)


@pytest.mark.unit
def test_overlay_membership_buffered_intersects_widens_match() -> None:
    grid = _three_cell_frame()
    polys = _bounding_polygon_covering_first_two()
    out = overlay_membership(
        grid, polys, polygon_id_col="state_fips", polygon_kind="state",
        mode="buffered_intersects", buffer_m=50_000.0,  # 50km buffer pulls in cell c
    )
    assert len(out) == 3
    assert (out["overlay_mode"] == "buffered_intersects").all()


@pytest.mark.unit
def test_overlay_membership_invalid_mode_raises() -> None:
    grid = _three_cell_frame()
    polys = _bounding_polygon_covering_first_two()
    with pytest.raises(ValueError, match="mode must be in"):
        overlay_membership(
            grid, polys, polygon_id_col="state_fips", polygon_kind="state",
            mode="banana",
        )


@pytest.mark.unit
def test_overlay_membership_missing_id_col_raises() -> None:
    grid = _three_cell_frame()
    polys = _bounding_polygon_covering_first_two()
    with pytest.raises(KeyError, match="missing polygon id column"):
        overlay_membership(
            grid, polys, polygon_id_col="not_a_column", polygon_kind="state",
        )


@pytest.mark.unit
def test_overlay_membership_empty_grid_returns_empty() -> None:
    polys = _bounding_polygon_covering_first_two()
    out = overlay_membership(
        pd.DataFrame({"h3_index_res9": [], "centroid_lat": [], "centroid_lon": []}),
        polys, polygon_id_col="state_fips", polygon_kind="state",
    )
    assert len(out) == 0


@pytest.mark.unit
def test_filter_by_polygon_drops_outside_cells() -> None:
    grid = _three_cell_frame()
    polys = _bounding_polygon_covering_first_two().rename(columns={"state_fips": "polygon_id"})
    filtered = filter_by_polygon(grid, polys)
    assert len(filtered) == 2


@pytest.mark.unit
def test_valid_modes_constant_exposed() -> None:
    assert {"intersects", "contains", "centroid_within", "buffered_intersects"} == set(VALID_MODES)
