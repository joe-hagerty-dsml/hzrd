"""Pin-equivalence: terrain pipeline's distance-to-coast computed via
``foundation.spatial.distance_to_features`` should match the silver-precomputed
``distance_to_coast_km`` path within numerical tolerance.

Catches regressions in either the spatial framework distance helper or the
terrain pipeline's geometry adapter.
"""

from __future__ import annotations

import datetime

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from hazard_platform.foundation.terrain import (
    TerrainFoundationConfig,
    TerrainFoundationPipeline,
)


def _grid_terrain_frame() -> pd.DataFrame:
    cells = []
    for i in range(5):
        lat = 41.5 + 0.02 * i
        lon = -71.4
        cells.append(
            {
                "h3_index_res9": h3.latlng_to_cell(lat, lon, 9),
                "grid_cell_id": f"g_{i}",
                "h3_res7": h3.latlng_to_cell(lat, lon, 7),
                "h3_res8": h3.latlng_to_cell(lat, lon, 8),
                "centroid_lat": lat,
                "centroid_lon": lon,
                "elevation_m": 10.0 + i * 5.0,
                "slope_deg": 3.0,
                "aspect_deg": 180.0,
                "valid_from": datetime.date(2025, 1, 1),
            }
        )
    return pd.DataFrame(cells)


def _landcover_for(terrain: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"h3_index_res9": terrain["h3_index_res9"], "nlcd_class": 41})


def _coast_geometry_east_of_cells() -> gpd.GeoDataFrame:
    # Meridian east of the cells, so distance grows as cells move north
    return gpd.GeoDataFrame(
        geometry=[LineString([(-71.0, 41.0), (-71.0, 42.0)])],
        crs="EPSG:4326",
    )


@pytest.mark.unit
def test_terrain_pipeline_accepts_coast_geometry_and_matches_silver_path() -> None:
    terrain = _grid_terrain_frame()
    landcover = _landcover_for(terrain)
    coast_gdf = _coast_geometry_east_of_cells()

    # Foundation-delegation path
    pipe_a = TerrainFoundationPipeline(TerrainFoundationConfig())
    outputs_a = pipe_a.run(terrain, landcover, coast_geometry_gdf=coast_gdf)

    # Build the equivalent silver-precomputed coast_df from the same delegated
    # distance call, then run the pipeline through the legacy path.
    coast_df = pipe_a._coast_df_from_geometry(terrain, coast_gdf)
    pipe_b = TerrainFoundationPipeline(TerrainFoundationConfig())
    outputs_b = pipe_b.run(terrain, landcover, coast_df)

    a = outputs_a["grid_static_coastal_exposure"]
    b = outputs_b["grid_static_coastal_exposure"]
    np.testing.assert_allclose(
        a["distance_to_coast_km"].to_numpy(),
        b["distance_to_coast_km"].to_numpy(),
    )
    np.testing.assert_allclose(
        a["coastal_exposure"].to_numpy(),
        b["coastal_exposure"].to_numpy(),
    )


@pytest.mark.unit
def test_terrain_pipeline_raises_when_no_coast_supplied() -> None:
    terrain = _grid_terrain_frame()
    landcover = _landcover_for(terrain)
    with pytest.raises(ValueError, match="coast_df or coast_geometry_gdf"):
        TerrainFoundationPipeline(TerrainFoundationConfig()).run(terrain, landcover)


@pytest.mark.unit
def test_terrain_pipeline_coast_distance_decreases_eastward() -> None:
    # Cells at lat 41.5, lon -71.4 / -71.2 / -71.05 — closer to meridian at -71.0
    cells = []
    for i, lon in enumerate([-71.4, -71.2, -71.05]):
        cells.append(
            {
                "h3_index_res9": h3.latlng_to_cell(41.5, lon, 9),
                "grid_cell_id": f"g_{i}",
                "h3_res7": h3.latlng_to_cell(41.5, lon, 7),
                "h3_res8": h3.latlng_to_cell(41.5, lon, 8),
                "centroid_lat": 41.5,
                "centroid_lon": lon,
                "elevation_m": 10.0,
                "slope_deg": 1.0,
                "aspect_deg": 90.0,
                "valid_from": datetime.date(2025, 1, 1),
            }
        )
    terrain = pd.DataFrame(cells)
    landcover = _landcover_for(terrain)
    coast = _coast_geometry_east_of_cells()
    pipe = TerrainFoundationPipeline(TerrainFoundationConfig())
    out = pipe.run(terrain, landcover, coast_geometry_gdf=coast)
    distances = out["grid_static_coastal_exposure"]["distance_to_coast_km"].to_numpy()
    assert distances[0] > distances[1] > distances[2]
