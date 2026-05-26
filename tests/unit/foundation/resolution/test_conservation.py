"""Tests for mass-conservation checks on resolution transforms."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.resolution.conservation import (
    conservation_residuals,
    max_residual,
    validate_mass_conservation,
)
from hazard_platform.foundation.resolution.crosswalks import build_resolution_crosswalk
from hazard_platform.foundation.resolution.downscaling import downscale_to_hex


def _source() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grid_cell_id": ["g0", "g1"],
            "centroid_lat": [41.5, 41.7],
            "centroid_lon": [-71.5, -71.5],
            "precip_mm": [4.0, 8.0],
        }
    )


def _hexes() -> pd.DataFrame:
    # Two hexes near g0, two near g1.
    return pd.DataFrame(
        {
            "h3_index_res9": ["a", "b", "c", "d"],
            "centroid_lat": [41.50, 41.51, 41.69, 41.71],
            "centroid_lon": [-71.50, -71.49, -71.50, -71.51],
        }
    )


@pytest.mark.unit
def test_nearest_downscale_conserves_mass() -> None:
    src, hexes = _source(), _hexes()
    ds = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=hexes,
        variable="precip_mm", method="nearest",
    )
    xwalk = build_resolution_crosswalk(src, hexes)
    after = ds.merge(
        xwalk[["target_hex_id", "area_weight"]],
        left_on="h3_index_res9", right_on="target_hex_id",
    )
    assert validate_mass_conservation(
        src, after, variable="precip_mm", before_id_col="grid_cell_id", tol=1e-9
    )
    resid = max_residual(src, after, variable="precip_mm", before_id_col="grid_cell_id")
    assert resid == pytest.approx(0.0)


@pytest.mark.unit
def test_residuals_frame_has_one_row_per_overlapping_source() -> None:
    src, hexes = _source(), _hexes()
    ds = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=hexes,
        variable="precip_mm", method="nearest",
    )
    xwalk = build_resolution_crosswalk(src, hexes)
    after = ds.merge(
        xwalk[["target_hex_id", "area_weight"]],
        left_on="h3_index_res9", right_on="target_hex_id",
    )
    res = conservation_residuals(src, after, variable="precip_mm", before_id_col="grid_cell_id")
    assert set(res.index) == {"g0", "g1"}


@pytest.mark.unit
def test_perturbed_after_breaks_conservation() -> None:
    src, hexes = _source(), _hexes()
    ds = downscale_to_hex(
        src, source_resolution_m=4000.0, target_hex_df=hexes,
        variable="precip_mm", method="nearest",
    )
    xwalk = build_resolution_crosswalk(src, hexes)
    after = ds.merge(
        xwalk[["target_hex_id", "area_weight"]],
        left_on="h3_index_res9", right_on="target_hex_id",
    )
    after.loc[0, "precip_mm"] += 5.0  # inject non-conserving error
    assert not validate_mass_conservation(
        src, after, variable="precip_mm", before_id_col="grid_cell_id", tol=1e-6
    )
