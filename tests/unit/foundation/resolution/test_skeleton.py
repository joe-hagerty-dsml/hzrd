"""Sentinel tests for the resolution framework skeleton."""

from __future__ import annotations

import pytest

from hazard_platform.foundation import resolution
from hazard_platform.foundation.resolution import (
    conservation,
    downscaling,
    schemas,
    upscaling,
)
from hazard_platform.schemas._registry import list_schemas


@pytest.mark.unit
def test_config_defaults() -> None:
    cfg = resolution.ResolutionFrameworkConfig()
    assert cfg.canonical_met_resolution_m == 4000
    assert cfg.canonical_hex_resolution_m == 70
    assert cfg.enforce_mass_conservation is True


@pytest.mark.unit
def test_4_tables_registered() -> None:
    assert len(schemas.TABLE_SCHEMAS) == 4
    keys = list_schemas("foundation")
    for name in schemas.TABLE_SCHEMAS:
        assert f"foundation.{name}" in keys


@pytest.mark.unit
def test_kernels_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="downscale_to_hex"):
        downscaling.downscale_to_hex(None, source_resolution_m=4000.0,
                                     target_hex_df=None, variable="t", method="bilinear")
    with pytest.raises(NotImplementedError, match="aggregate_to_polygon"):
        upscaling.aggregate_to_polygon(None, None, variable="t", agg_method="mean")
    with pytest.raises(NotImplementedError, match="validate_mass_conservation"):
        conservation.validate_mass_conservation(None, None, variable="t")
