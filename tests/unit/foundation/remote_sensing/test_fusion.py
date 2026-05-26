"""Tests for multi-source observation fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing.fusion import (
    confidence_weighted_blend,
    fuse_observations,
)


@pytest.mark.unit
def test_blend_weights_toward_high_confidence() -> None:
    # Two obs: 0.2 (conf 0.1) and 0.8 (conf 0.9) -> close to 0.8.
    val = confidence_weighted_blend(np.array([0.2, 0.8]), np.array([0.1, 0.9]))
    assert val == pytest.approx((0.1 * 0.2 + 0.9 * 0.8) / 1.0)
    assert val > 0.7


@pytest.mark.unit
def test_blend_ignores_nan_observations() -> None:
    val = confidence_weighted_blend(np.array([np.nan, 0.5]), np.array([0.9, 0.5]))
    assert val == pytest.approx(0.5)


@pytest.mark.unit
def test_blend_all_invalid_returns_nan() -> None:
    assert np.isnan(confidence_weighted_blend(np.array([np.nan]), np.array([0.0])))


def _multi_source() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": ["a", "a", "a", "a"],
            "variable": ["ndvi", "ndvi", "ndvi", "ndvi"],
            "date": [pd.Timestamp("2025-06-01")] * 2 + [pd.Timestamp("2025-06-09")] * 2,
            "source_sensor": ["MODIS", "Sentinel-2", "MODIS", "Sentinel-2"],
            "observation_value": [0.5, 0.7, 0.4, 0.6],
            "observation_confidence": [0.5, 0.9, 0.5, 0.9],
        }
    )


@pytest.mark.unit
def test_fuse_produces_one_row_per_group() -> None:
    fused, _ = fuse_observations(_multi_source())
    assert len(fused) == 2  # two dates
    # Fused value weighted toward Sentinel-2 (higher confidence).
    first = fused.sort_values("date").iloc[0]
    assert first["observation_value"] == pytest.approx((0.5 * 0.5 + 0.9 * 0.7) / 1.4)


@pytest.mark.unit
def test_fusion_log_records_sensors_and_weights() -> None:
    _, log = fuse_observations(_multi_source())
    assert len(log) == 1
    row = log.iloc[0]
    assert row["variable"] == "ndvi"
    assert row["fusion_method"] == "confidence_weighted_blend"
    assert "MODIS" in row["source_sensors"] and "Sentinel-2" in row["source_sensors"]
    assert "MODIS:" in row["blend_weights"]


@pytest.mark.unit
def test_fuse_empty_returns_empty() -> None:
    empty = pd.DataFrame(
        columns=["h3_index_res9", "variable", "date", "source_sensor",
                 "observation_value", "observation_confidence"]
    )
    fused, log = fuse_observations(empty)
    assert fused.empty and log.empty
