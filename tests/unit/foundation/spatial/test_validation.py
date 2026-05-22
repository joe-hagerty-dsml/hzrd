"""Tests for foundation.spatial.validation."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.spatial.validation import (
    validate_canonical_grid,
    validate_canonical_hex,
)


def _valid_grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grid_cell_id": ["g1", "g2"],
            "grid_row": [0, 0],
            "grid_col": [0, 1],
            "centroid_lat": [41.5, 41.5],
            "centroid_lon": [-71.5, -71.4],
        }
    )


def _valid_hex() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": ["a", "b"],
            "centroid_lat": [41.5, 41.6],
            "centroid_lon": [-71.5, -71.4],
        }
    )


@pytest.mark.unit
def test_validate_canonical_grid_accepts_valid_frame() -> None:
    validate_canonical_grid(_valid_grid())  # no raise


@pytest.mark.unit
def test_validate_canonical_grid_missing_column_raises() -> None:
    df = _valid_grid().drop(columns="grid_row")
    with pytest.raises(ValueError, match="missing columns"):
        validate_canonical_grid(df)


@pytest.mark.unit
def test_validate_canonical_grid_duplicate_id_raises() -> None:
    df = _valid_grid()
    df.loc[1, "grid_cell_id"] = "g1"
    with pytest.raises(ValueError, match="grid_cell_id values must be unique"):
        validate_canonical_grid(df)


@pytest.mark.unit
def test_validate_canonical_grid_out_of_range_lat_raises() -> None:
    df = _valid_grid()
    df.loc[0, "centroid_lat"] = 95.0
    with pytest.raises(ValueError, match="centroid_lat"):
        validate_canonical_grid(df)


@pytest.mark.unit
def test_validate_canonical_hex_accepts_valid_frame() -> None:
    validate_canonical_hex(_valid_hex())


@pytest.mark.unit
def test_validate_canonical_hex_duplicate_id_raises() -> None:
    df = _valid_hex()
    df.loc[1, "h3_index_res9"] = "a"
    with pytest.raises(ValueError, match="h3_index_res9 values must be unique"):
        validate_canonical_hex(df)
