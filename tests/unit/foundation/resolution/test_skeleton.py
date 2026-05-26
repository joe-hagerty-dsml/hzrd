"""Sentinel tests for the resolution framework (post Phase 5c activation)."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation import resolution
from hazard_platform.foundation.resolution import downscaling, schemas
from hazard_platform.schemas._registry import list_schemas


@pytest.mark.unit
def test_config_defaults() -> None:
    cfg = resolution.ResolutionFrameworkConfig()
    assert cfg.canonical_met_resolution_m == 4000
    assert cfg.canonical_hex_resolution_m == 70
    assert cfg.enforce_mass_conservation is True
    assert cfg.framework_version == "0.2.0"
    # Source catalog seeded by default.
    assert {s.source_name for s in cfg.sources} >= {"gridmet", "dem"}


@pytest.mark.unit
def test_4_tables_registered() -> None:
    assert len(schemas.TABLE_SCHEMAS) == 4
    keys = list_schemas("foundation")
    for name in schemas.TABLE_SCHEMAS:
        assert f"foundation.{name}" in keys


@pytest.mark.unit
def test_deferred_downscale_methods_raise() -> None:
    hexes = pd.DataFrame(
        {"h3_index_res9": ["a"], "centroid_lat": [41.5], "centroid_lon": [-71.5]}
    )
    src = pd.DataFrame(
        {"grid_cell_id": ["g"], "centroid_lat": [41.5], "centroid_lon": [-71.5], "t": [1.0]}
    )
    for method in ("topographic", "terrain_exposure"):
        with pytest.raises(NotImplementedError, match=method):
            downscaling.downscale_to_hex(
                src, source_resolution_m=4000.0, target_hex_df=hexes,
                variable="t", method=method,
            )
