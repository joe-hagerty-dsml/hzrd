"""Neighbor-graph builders for grid (rectangular) and hex (H3) domains.

Produces edge lists shaped to land directly in the
``spatial_neighbor_graph_grid`` and ``spatial_neighbor_graph_hex`` foundation
tables — one row per ``(cell, neighbor, k_hop)`` triple with an inverse-
distance edge weight.

Hex neighbors come from ``h3.grid_disk``; ring distances are the H3 ring
index (1..k). Grid neighbors come from explicit (row, col) integer offsets
with a Chebyshev radius of ``k``. Edge weights are normalized per source cell
so the row sums to 1.0, matching what hydrology lateral redistribution
expects.
"""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd


def build_hex_neighbor_graph(
    hex_df: pd.DataFrame,
    *,
    k: int = 1,
    hex_id_col: str = "h3_index_res9",
    keep_outside_domain: bool = False,
) -> pd.DataFrame:
    """Return an edge list of k-hop H3 neighbors restricted to ``hex_df`` cells.

    Args:
        hex_df: Frame containing the canonical hex column.
        k: Ring radius (1..N). Each ring level yields its own ``k_hop`` value.
        hex_id_col: Name of the H3 index column on ``hex_df``.
        keep_outside_domain: If True, keep neighbor cells that aren't in
            ``hex_df``. Useful for hydrology boundary handling. Defaults to
            False (lateral graph is closed inside the domain).

    Returns:
        DataFrame with columns ``hex_id``, ``neighbor_hex_id``, ``k_hop``,
        ``edge_weight``. Edge weights = (1/k_hop), normalized per source cell.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}")
    if hex_id_col not in hex_df.columns:
        raise KeyError(f"hex_df missing required column {hex_id_col!r}")

    cells = list(hex_df[hex_id_col].astype(str).unique())
    cell_set = set(cells)

    records: list[dict] = []
    for cell in cells:
        # h3.grid_ring(cell, ring) returns *exactly* ring r neighbors.
        for ring in range(1, k + 1):
            neighbors = h3.grid_ring(cell, ring)
            for nb in neighbors:
                if not keep_outside_domain and nb not in cell_set:
                    continue
                records.append(
                    {
                        "hex_id": cell,
                        "neighbor_hex_id": nb,
                        "k_hop": ring,
                    }
                )

    df = pd.DataFrame(records, columns=["hex_id", "neighbor_hex_id", "k_hop"])
    if df.empty:
        df["edge_weight"] = pd.Series(dtype=float)
        return df

    df["raw_weight"] = 1.0 / df["k_hop"].astype(float)
    sums = df.groupby("hex_id")["raw_weight"].transform("sum")
    df["edge_weight"] = np.where(sums > 0, df["raw_weight"] / sums, 0.0)
    return df.drop(columns="raw_weight")


def build_grid_neighbor_graph(
    grid_df: pd.DataFrame,
    *,
    k: int = 1,
    cell_id_col: str = "grid_cell_id",
    row_col: str = "grid_row",
    col_col: str = "grid_col",
    keep_outside_domain: bool = False,
) -> pd.DataFrame:
    """Return an edge list of Chebyshev-k neighbors on a rectangular grid.

    ``grid_df`` is expected to carry integer ``grid_row`` and ``grid_col``
    coordinates per cell (the gridmet 4km grid is the canonical use case).

    Args:
        grid_df: Frame with cell id + integer row/col columns.
        k: Chebyshev radius (>=1). All cells within (|dr| + |dc|) <= k are
            included; rank is set to ``max(|dr|, |dc|)``.
        cell_id_col: Name of the cell-id column.
        row_col: Name of the integer row column.
        col_col: Name of the integer column column.
        keep_outside_domain: If True, keep neighbor coords that aren't in
            ``grid_df``. Defaults to False.

    Returns:
        DataFrame with columns ``grid_cell_id``, ``neighbor_grid_cell_id``,
        ``k_hop``, ``edge_weight``.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}")
    for col in (cell_id_col, row_col, col_col):
        if col not in grid_df.columns:
            raise KeyError(f"grid_df missing required column {col!r}")

    coords = grid_df[[cell_id_col, row_col, col_col]].drop_duplicates()
    coord_to_id: dict[tuple[int, int], str] = {
        (int(r), int(c)): str(cid)
        for cid, r, c in coords[[cell_id_col, row_col, col_col]].itertuples(index=False)
    }

    records: list[dict] = []
    for (r, c), cid in coord_to_id.items():
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                if dr == 0 and dc == 0:
                    continue
                k_hop = max(abs(dr), abs(dc))
                if k_hop > k:
                    continue
                key = (r + dr, c + dc)
                nb_id = coord_to_id.get(key)
                if nb_id is None:
                    if not keep_outside_domain:
                        continue
                    nb_id = f"OUTSIDE_{key[0]}_{key[1]}"
                records.append(
                    {
                        "grid_cell_id": cid,
                        "neighbor_grid_cell_id": nb_id,
                        "k_hop": k_hop,
                    }
                )

    df = pd.DataFrame(records, columns=["grid_cell_id", "neighbor_grid_cell_id", "k_hop"])
    if df.empty:
        df["edge_weight"] = pd.Series(dtype=float)
        return df

    df["raw_weight"] = 1.0 / df["k_hop"].astype(float)
    sums = df.groupby("grid_cell_id")["raw_weight"].transform("sum")
    df["edge_weight"] = np.where(sums > 0, df["raw_weight"] / sums, 0.0)
    return df.drop(columns="raw_weight")
