"""Tests for foundation.spatial.topology — neighbor graph builders."""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.spatial.topology import (
    build_grid_neighbor_graph,
    build_hex_neighbor_graph,
)


def _hex_frame_around(center_lat: float, center_lon: float, k: int) -> pd.DataFrame:
    center = h3.latlng_to_cell(center_lat, center_lon, 9)
    cells = list(h3.grid_disk(center, k))
    lats, lons = zip(*[h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame(
        {"h3_index_res9": cells, "centroid_lat": lats, "centroid_lon": lons}
    )


@pytest.mark.unit
def test_hex_neighbor_graph_k1_returns_6_per_interior_cell() -> None:
    df = _hex_frame_around(41.6, -71.5, k=2)
    edges = build_hex_neighbor_graph(df, k=1)
    # The center cell has 6 neighbors; check it explicitly.
    center = h3.latlng_to_cell(41.6, -71.5, 9)
    center_edges = edges[edges["hex_id"] == center]
    assert len(center_edges) == 6
    assert (center_edges["k_hop"] == 1).all()


@pytest.mark.unit
def test_hex_neighbor_graph_weights_sum_to_one_per_cell() -> None:
    df = _hex_frame_around(41.6, -71.5, k=2)
    edges = build_hex_neighbor_graph(df, k=2)
    sums = edges.groupby("hex_id")["edge_weight"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)


@pytest.mark.unit
def test_hex_neighbor_graph_k2_has_both_rings() -> None:
    df = _hex_frame_around(41.6, -71.5, k=2)
    edges = build_hex_neighbor_graph(df, k=2)
    assert set(edges["k_hop"].unique()) == {1, 2}


@pytest.mark.unit
def test_hex_neighbor_graph_drops_outside_domain_by_default() -> None:
    df = _hex_frame_around(41.6, -71.5, k=1)
    edges = build_hex_neighbor_graph(df, k=1)
    # Every neighbor must be in the supplied frame.
    assert set(edges["neighbor_hex_id"]).issubset(set(df["h3_index_res9"]))


@pytest.mark.unit
def test_hex_neighbor_graph_keep_outside_domain_extends_set() -> None:
    df = _hex_frame_around(41.6, -71.5, k=1)
    closed = build_hex_neighbor_graph(df, k=1, keep_outside_domain=False)
    open_ = build_hex_neighbor_graph(df, k=1, keep_outside_domain=True)
    assert len(open_) > len(closed)


@pytest.mark.unit
def test_hex_neighbor_graph_raises_on_bad_k() -> None:
    df = _hex_frame_around(41.6, -71.5, k=1)
    with pytest.raises(ValueError, match="k must be >= 1"):
        build_hex_neighbor_graph(df, k=0)


@pytest.mark.unit
def test_grid_neighbor_graph_3x3_center_has_8_neighbors() -> None:
    rows = []
    for r in range(3):
        for c in range(3):
            rows.append({"grid_cell_id": f"g_{r}_{c}", "grid_row": r, "grid_col": c})
    grid = pd.DataFrame(rows)
    edges = build_grid_neighbor_graph(grid, k=1)
    center_edges = edges[edges["grid_cell_id"] == "g_1_1"]
    assert len(center_edges) == 8
    assert (center_edges["k_hop"] == 1).all()


@pytest.mark.unit
def test_grid_neighbor_graph_weights_sum_to_one_per_cell() -> None:
    rows = [
        {"grid_cell_id": f"g_{r}_{c}", "grid_row": r, "grid_col": c}
        for r in range(3) for c in range(3)
    ]
    grid = pd.DataFrame(rows)
    edges = build_grid_neighbor_graph(grid, k=1)
    sums = edges.groupby("grid_cell_id")["edge_weight"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)


@pytest.mark.unit
def test_grid_neighbor_graph_k2_has_two_rings() -> None:
    rows = [
        {"grid_cell_id": f"g_{r}_{c}", "grid_row": r, "grid_col": c}
        for r in range(5) for c in range(5)
    ]
    grid = pd.DataFrame(rows)
    edges = build_grid_neighbor_graph(grid, k=2)
    assert set(edges["k_hop"].unique()) == {1, 2}
