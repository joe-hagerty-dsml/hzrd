"""Tests for foundation.spatial.crs."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import Point, Polygon

from hazard_platform.foundation.spatial.crs import reproject_geometry, transform_coords


@pytest.mark.unit
def test_reproject_geometry_identity_returns_input() -> None:
    p = Point(-71.5, 41.6)
    out = reproject_geometry(p, source_crs="EPSG:4326", target_crs="EPSG:4326")
    assert out is p


@pytest.mark.unit
def test_reproject_geometry_point_lonlat_to_albers() -> None:
    # Providence, RI -> EPSG:5070 (Albers CONUS) gives metric coords
    p = Point(-71.4128, 41.8240)
    proj = reproject_geometry(p, source_crs="EPSG:4326", target_crs="EPSG:5070")
    # rough sanity: should be in millions of metres on x, ~2M m on y
    assert 1_500_000 < proj.x < 2_500_000
    assert 2_000_000 < proj.y < 3_000_000


@pytest.mark.unit
def test_reproject_geometry_polygon_round_trip() -> None:
    box = Polygon([(-71.5, 41.6), (-71.4, 41.6), (-71.4, 41.7), (-71.5, 41.7)])
    proj = reproject_geometry(box, source_crs="EPSG:4326", target_crs="EPSG:5070")
    back = reproject_geometry(proj, source_crs="EPSG:5070", target_crs="EPSG:4326")
    # Round-trip should preserve corner coordinates to ~1e-6 degrees
    for orig, rt in zip(box.exterior.coords, back.exterior.coords):
        assert math.isclose(orig[0], rt[0], abs_tol=1e-6)
        assert math.isclose(orig[1], rt[1], abs_tol=1e-6)


@pytest.mark.unit
def test_transform_coords_re_exported() -> None:
    # transform_coords is the array form already exported from hazard_platform.spatial.crs.
    import numpy as np

    lons = np.array([-71.5, -71.4])
    lats = np.array([41.6, 41.7])
    x, y = transform_coords(lons, lats, "EPSG:4326", "EPSG:5070")
    assert x.shape == (2,) and y.shape == (2,)
    assert (x > 0).all()
