"""Tests for resolution crosswalk construction."""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.resolution.crosswalks import build_resolution_crosswalk


def _grid() -> pd.DataFrame:
    rows = []
    for r in range(2):
        for c in range(2):
            rows.append(
                {
                    "grid_cell_id": f"g_{r}_{c}",
                    "centroid_lat": 41.5 + 0.1 * r,
                    "centroid_lon": -71.5 + 0.1 * c,
                }
            )
    return pd.DataFrame(rows)


def _hexes(center_lat, center_lon, k=2) -> pd.DataFrame:
    center = h3.latlng_to_cell(center_lat, center_lon, 9)
    cells = list(h3.grid_disk(center, k))
    lats, lons = zip(*[h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame(
        {"h3_index_res9": cells, "centroid_lat": lats, "centroid_lon": lons}
    )


@pytest.mark.unit
def test_weights_sum_to_one_per_source_cell() -> None:
    grid = _grid()
    hexes = _hexes(41.55, -71.45, k=2)
    xwalk = build_resolution_crosswalk(grid, hexes)
    sums = xwalk.groupby("source_grid_cell_id")["area_weight"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)


@pytest.mark.unit
def test_every_hex_assigned_exactly_once() -> None:
    grid = _grid()
    hexes = _hexes(41.55, -71.45, k=2)
    xwalk = build_resolution_crosswalk(grid, hexes)
    assert len(xwalk) == len(hexes)
    assert not xwalk["target_hex_id"].duplicated().any()


@pytest.mark.unit
def test_existing_grid_cell_assignment_is_respected() -> None:
    grid = _grid()
    hexes = _hexes(41.55, -71.45, k=1)
    hexes["grid_cell_id"] = "g_0_0"  # force all into one source cell
    xwalk = build_resolution_crosswalk(grid, hexes)
    assert (xwalk["source_grid_cell_id"] == "g_0_0").all()
    np.testing.assert_allclose(xwalk["area_weight"].to_numpy(), 1.0 / len(hexes))


@pytest.mark.unit
def test_empty_hex_returns_empty_frame() -> None:
    grid = _grid()
    empty = pd.DataFrame(columns=["h3_index_res9", "centroid_lat", "centroid_lon"])
    xwalk = build_resolution_crosswalk(grid, empty)
    assert xwalk.empty
    assert list(xwalk.columns) == ["source_grid_cell_id", "target_hex_id", "area_weight"]
