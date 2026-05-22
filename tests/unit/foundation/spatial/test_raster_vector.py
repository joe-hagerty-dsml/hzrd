"""Tests for foundation.spatial.raster_vector."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Polygon

from hazard_platform.foundation.spatial.raster_vector import (
    aggregate_raster_to_polygon,
    sample_raster_to_hex,
)


@pytest.fixture
def synthetic_raster() -> xr.DataArray:
    # 10x10 raster covering a small lat/lon box with value = lat + lon
    lats = np.linspace(41.0, 42.0, 10)
    lons = np.linspace(-72.0, -71.0, 10)
    data = lats[:, None] + lons[None, :]
    return xr.DataArray(
        data, coords={"lat": lats, "lon": lons}, dims=("lat", "lon"), name="test",
    )


@pytest.mark.unit
def test_sample_raster_to_hex_bilinear_matches_synthetic(synthetic_raster) -> None:
    hex_df = pd.DataFrame(
        {
            "h3_index_res9": ["h1", "h2"],
            "centroid_lat": [41.5, 41.7],
            "centroid_lon": [-71.5, -71.3],
        }
    )
    out = sample_raster_to_hex(synthetic_raster, hex_df, value_col="elev")
    assert list(out.columns) == ["h3_index_res9", "elev"]
    # Bilinear interp at (41.5, -71.5) should equal 41.5 + (-71.5) = -30.0
    np.testing.assert_allclose(out["elev"].iloc[0], -30.0, atol=1e-6)
    np.testing.assert_allclose(out["elev"].iloc[1], 41.7 + (-71.3), atol=1e-6)


@pytest.mark.unit
def test_sample_raster_to_hex_nearest_returns_grid_value(synthetic_raster) -> None:
    hex_df = pd.DataFrame(
        {
            "h3_index_res9": ["h1"],
            "centroid_lat": [41.0],
            "centroid_lon": [-72.0],
        }
    )
    out = sample_raster_to_hex(synthetic_raster, hex_df, method="nearest")
    # Exact grid point: 41.0 + -72.0 = -31.0
    np.testing.assert_allclose(out["value"].iloc[0], -31.0, atol=1e-9)


@pytest.mark.unit
def test_sample_raster_to_hex_invalid_method_raises(synthetic_raster) -> None:
    hex_df = pd.DataFrame(
        {"h3_index_res9": ["h1"], "centroid_lat": [41.5], "centroid_lon": [-71.5]}
    )
    with pytest.raises(ValueError, match="method must be"):
        sample_raster_to_hex(synthetic_raster, hex_df, method="cubic")


@pytest.mark.unit
def test_sample_raster_to_hex_empty_returns_empty(synthetic_raster) -> None:
    hex_df = pd.DataFrame({"h3_index_res9": [], "centroid_lat": [], "centroid_lon": []})
    out = sample_raster_to_hex(synthetic_raster, hex_df)
    assert len(out) == 0


@pytest.mark.unit
def test_aggregate_raster_to_polygon_mean(synthetic_raster) -> None:
    # Polygon covering lat 41.4..41.6, lon -71.6..-71.4 (~middle of raster)
    poly = Polygon(
        [(-71.6, 41.4), (-71.4, 41.4), (-71.4, 41.6), (-71.6, 41.6)]
    )
    polys = gpd.GeoDataFrame(
        {"polygon_id": ["p1"]}, geometry=[poly], crs="EPSG:4326",
    )
    out = aggregate_raster_to_polygon(synthetic_raster, polys, method="area_weighted_mean")
    assert len(out) == 1
    # Mean of (lat+lon) ~ (41.5 + -71.5) = -30 ± small
    np.testing.assert_allclose(out["value"].iloc[0], -30.0, atol=0.2)


@pytest.mark.unit
def test_aggregate_raster_to_polygon_sum_is_positive(synthetic_raster) -> None:
    # Shift to fully positive values to test sum cleanly
    raster = synthetic_raster + 100.0
    poly = Polygon(
        [(-71.6, 41.4), (-71.4, 41.4), (-71.4, 41.6), (-71.6, 41.6)]
    )
    polys = gpd.GeoDataFrame({"polygon_id": ["p1"]}, geometry=[poly], crs="EPSG:4326")
    out = aggregate_raster_to_polygon(raster, polys, method="sum")
    assert out["value"].iloc[0] > 0


@pytest.mark.unit
def test_aggregate_raster_to_polygon_invalid_method_raises(synthetic_raster) -> None:
    polys = gpd.GeoDataFrame(
        {"polygon_id": ["p1"]},
        geometry=[Polygon([(-71.6, 41.4), (-71.4, 41.4), (-71.4, 41.6), (-71.6, 41.6)])],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="method must be one of"):
        aggregate_raster_to_polygon(synthetic_raster, polys, method="median")
