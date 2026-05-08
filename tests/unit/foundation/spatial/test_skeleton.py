"""Sentinel tests for the spatial framework skeleton.

Confirms package imports cleanly, registers its 15 spec tables, and that
unimplemented kernels raise NotImplementedError so callers fail loudly
rather than silently producing wrong results.
"""

from __future__ import annotations

import pytest

from hazard_platform.foundation import spatial
from hazard_platform.foundation.spatial import crs, overlays, schemas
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
def test_kernels_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="reproject_geometry"):
        crs.reproject_geometry(None, source_crs="x", target_crs="y")
    with pytest.raises(NotImplementedError, match="overlay_membership"):
        overlays.overlay_membership(None, None, polygon_id_col="x")
