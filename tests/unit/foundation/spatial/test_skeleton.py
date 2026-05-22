"""Framework-level smoke tests for the activated spatial framework.

Per-module tests live next to this file; this file only checks that
the framework still registers all 15 spec tables and that the config
defaults match the master spec.
"""

from __future__ import annotations

import pytest

from hazard_platform.foundation import spatial
from hazard_platform.foundation.spatial import schemas
from hazard_platform.schemas._registry import list_schemas


@pytest.mark.unit
def test_config_defaults() -> None:
    cfg = spatial.SpatialFrameworkConfig()
    assert cfg.storage_crs == "EPSG:4326"
    assert cfg.canonical_grid_resolution_m == 4000
    assert cfg.canonical_hex_resolution_m == 70


@pytest.mark.unit
def test_all_15_tables_registered() -> None:
    assert len(schemas.TABLE_SCHEMAS) == 15
    keys = list_schemas("foundation")
    for name in schemas.TABLE_SCHEMAS:
        assert f"foundation.{name}" in keys


@pytest.mark.unit
def test_public_api_surface() -> None:
    # Every spec module should be exposed from the package.
    expected = {
        "SpatialFrameworkConfig",
        "SpatialFrameworkPipeline",
        "reproject_geometry",
        "reproject_raster",
        "is_valid",
        "make_valid",
        "build_grid_neighbor_graph",
        "build_hex_neighbor_graph",
        "upwind_neighbors",
        "downslope_neighbors",
        "distance_to_features",
        "overlay_membership",
        "filter_by_polygon",
        "sample_raster_to_hex",
        "aggregate_raster_to_polygon",
        "stamp_lineage",
        "validate_canonical_grid",
        "validate_canonical_hex",
    }
    assert expected.issubset(set(spatial.__all__))
