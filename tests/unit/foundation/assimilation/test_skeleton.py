"""Sentinel tests for the assimilation framework's skeleton modules."""

from __future__ import annotations

import pytest

from hazard_platform.foundation import assimilation
from hazard_platform.foundation.assimilation import (
    observation_registry,
    schemas,
    state_adjustment,
    update,
)
from hazard_platform.schemas._registry import list_schemas


@pytest.mark.unit
def test_config_defaults() -> None:
    cfg = assimilation.AssimilationFrameworkConfig()
    assert cfg.default_mode == "confidence_weighted_blend"
    assert 0.0 <= cfg.obs_quality_floor <= 1.0


@pytest.mark.unit
def test_4_tables_registered() -> None:
    assert len(schemas.TABLE_SCHEMAS) == 4
    keys = list_schemas("foundation")
    for name in schemas.TABLE_SCHEMAS:
        assert f"foundation.{name}" in keys


@pytest.mark.unit
def test_skeleton_kernels_raise() -> None:
    with pytest.raises(NotImplementedError):
        observation_registry.register_observation_source("x", source_kind="y", latency_minutes=1)
    with pytest.raises(NotImplementedError):
        update.run_update(None, None, mode="kalman_like")
    with pytest.raises(NotImplementedError):
        state_adjustment.publish_state_adjustments(None)
