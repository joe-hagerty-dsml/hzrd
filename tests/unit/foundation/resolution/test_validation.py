"""Tests for crosswalk validation."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.resolution.validation import validate_crosswalk


def _valid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_grid_cell_id": ["g0", "g0", "g1"],
            "target_hex_id": ["a", "b", "c"],
            "area_weight": [0.5, 0.5, 1.0],
        }
    )


@pytest.mark.unit
def test_valid_crosswalk_passes() -> None:
    out = validate_crosswalk(_valid())
    assert len(out) == 3


@pytest.mark.unit
def test_missing_column_raises() -> None:
    bad = _valid().drop(columns=["area_weight"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_crosswalk(bad)


@pytest.mark.unit
def test_weights_not_summing_to_one_raises() -> None:
    bad = _valid()
    bad.loc[0, "area_weight"] = 0.9  # g0 now sums to 1.4
    with pytest.raises(ValueError, match="must sum to"):
        validate_crosswalk(bad)


@pytest.mark.unit
def test_negative_weight_raises() -> None:
    bad = _valid()
    bad.loc[0, "area_weight"] = -0.5
    bad.loc[1, "area_weight"] = 1.5
    with pytest.raises(ValueError, match="negative"):
        validate_crosswalk(bad)


@pytest.mark.unit
def test_duplicate_target_raises() -> None:
    bad = pd.DataFrame(
        {
            "source_grid_cell_id": ["g0", "g1"],
            "target_hex_id": ["a", "a"],
            "area_weight": [1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="more than one source"):
        validate_crosswalk(bad)


@pytest.mark.unit
def test_empty_crosswalk_passes() -> None:
    empty = pd.DataFrame(
        columns=["source_grid_cell_id", "target_hex_id", "area_weight"]
    )
    assert validate_crosswalk(empty).empty
