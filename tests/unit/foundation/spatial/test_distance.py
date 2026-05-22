"""Tests for foundation.spatial.distance."""

from __future__ import annotations

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from hazard_platform.foundation.spatial.distance import (
    distance_to_features,
    distance_to_many,
    known_feature_kinds,
)


def _two_cell_frame() -> pd.DataFrame:
    # Two H3 res-9 cells, one ~5km closer to the coast line below
    a = h3.latlng_to_cell(41.50, -71.30, 9)
    b = h3.latlng_to_cell(41.60, -71.30, 9)
    return pd.DataFrame(
        {
            "h3_index_res9": [a, b],
            "centroid_lat": [41.50, 41.60],
            "centroid_lon": [-71.30, -71.30],
        }
    )


@pytest.mark.unit
def test_distance_to_coast_metres_are_positive() -> None:
    grid = _two_cell_frame()
    # Coast as a meridian to the east of both cells
    coast = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[LineString([(-71.0, 41.0), (-71.0, 42.0)])],
        crs="EPSG:4326",
    )
    d = distance_to_features(grid, coast, feature_kind="coast")
    assert "distance_to_coast_m" in d.columns
    assert (d["distance_to_coast_m"] > 0).all()
    assert d["distance_to_coast_m"].iloc[0] > 10_000  # well above 10km


@pytest.mark.unit
def test_distance_to_features_unknown_kind_raises() -> None:
    grid = _two_cell_frame()
    coast = gpd.GeoDataFrame(geometry=[Point(-71.0, 41.5)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="not in known kinds"):
        distance_to_features(grid, coast, feature_kind="banana")


@pytest.mark.unit
def test_distance_to_features_empty_features_returns_nan() -> None:
    grid = _two_cell_frame()
    coast = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    d = distance_to_features(grid, coast, feature_kind="coast")
    assert len(d) == len(grid)
    assert d["distance_to_coast_m"].isna().all()


@pytest.mark.unit
def test_distance_to_features_empty_grid_returns_empty() -> None:
    coast = gpd.GeoDataFrame(geometry=[Point(-71.0, 41.5)], crs="EPSG:4326")
    d = distance_to_features(
        pd.DataFrame({"h3_index_res9": [], "centroid_lat": [], "centroid_lon": []}),
        coast,
        feature_kind="coast",
    )
    assert len(d) == 0


@pytest.mark.unit
def test_distance_to_many_combines_columns() -> None:
    grid = _two_cell_frame()
    coast = gpd.GeoDataFrame(
        geometry=[LineString([(-71.0, 41.0), (-71.0, 42.0)])],
        crs="EPSG:4326",
    )
    stream = gpd.GeoDataFrame(
        geometry=[LineString([(-71.30, 41.45), (-71.30, 41.55)])],
        crs="EPSG:4326",
    )
    out = distance_to_many(grid, {"coast": coast, "stream": stream})
    assert {"distance_to_coast_m", "distance_to_stream_m"}.issubset(out.columns)
    assert len(out) == 2


@pytest.mark.unit
def test_known_feature_kinds_nonempty() -> None:
    assert "coast" in known_feature_kinds()
    assert "stream" in known_feature_kinds()


@pytest.mark.unit
def test_distance_ranking_closer_cell_has_smaller_distance() -> None:
    # cell_a is 0.1° west of the meridian feature; cell_b is 0.2° west
    a = h3.latlng_to_cell(41.50, -71.10, 9)
    b = h3.latlng_to_cell(41.50, -71.20, 9)
    grid = pd.DataFrame(
        {
            "h3_index_res9": [a, b],
            "centroid_lat": [41.50, 41.50],
            "centroid_lon": [-71.10, -71.20],
        }
    )
    feat = gpd.GeoDataFrame(
        geometry=[LineString([(-71.0, 41.0), (-71.0, 42.0)])], crs="EPSG:4326",
    )
    d = distance_to_features(grid, feat, feature_kind="coast")
    d_a = d[d["h3_index_res9"] == a]["distance_to_coast_m"].iloc[0]
    d_b = d[d["h3_index_res9"] == b]["distance_to_coast_m"].iloc[0]
    assert d_a < d_b
