"""Resolution crosswalk builders.

A *resolution crosswalk* maps each fine-resolution target hex to exactly one
coarse source grid cell, with an ``area_weight`` per source cell that sums to
1.0 across that cell's children. The weights make the crosswalk a
mass-conserving apportionment operator: distributing a source cell's value to
its hexes by ``area_weight`` preserves the source total (see
:mod:`~hazard_platform.foundation.resolution.conservation`).

Assignment strategy, in order of preference:

1. If ``target_hex`` already carries a ``grid_cell_id`` column (e.g. produced
   by the spatial framework's grid/hex crosswalk), use it directly.
2. Otherwise assign each hex to the nearest source-cell centroid by planar
   distance on lat/lon. This is exact enough for crosswalk *assignment* at
   the domain scales we run; it is not a geodesic distance. For CONUS-scale
   runs supply the ``grid_cell_id`` column from the spatial framework instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _nearest_source_cell(
    source_grid: pd.DataFrame,
    target_hex: pd.DataFrame,
    *,
    source_id_col: str,
    lat_col: str,
    lon_col: str,
) -> np.ndarray:
    """Return, for each target hex row, the id of the nearest source cell.

    Uses a KD-tree over the source centroids (O(n log n)) so the assignment
    scales to CONUS-sized domains — a dense pairwise matrix would be hundreds
    of GiB at ~440k hexes x ~63k cells. Planar lat/lon nearest, not geodesic;
    adequate for crosswalk assignment at these scales.
    """
    from scipy.spatial import cKDTree

    s_pts = np.column_stack(
        [source_grid[lon_col].to_numpy(dtype=np.float64),
         source_grid[lat_col].to_numpy(dtype=np.float64)]
    )
    t_pts = np.column_stack(
        [target_hex[lon_col].to_numpy(dtype=np.float64),
         target_hex[lat_col].to_numpy(dtype=np.float64)]
    )
    _, idx = cKDTree(s_pts).query(t_pts, k=1)
    return source_grid[source_id_col].to_numpy()[idx]


def build_resolution_crosswalk(
    source_grid: pd.DataFrame,
    target_hex: pd.DataFrame,
    *,
    source_id_col: str = "grid_cell_id",
    target_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
) -> pd.DataFrame:
    """Build a source-grid -> target-hex apportionment crosswalk.

    Args:
        source_grid: Coarse grid frame with ``source_id_col`` + centroid lat/lon.
        target_hex: Fine hex frame with ``target_id_col`` + centroid lat/lon.
            If it already has ``source_id_col`` those assignments are used
            verbatim; otherwise hexes are assigned to the nearest source cell.
        source_id_col / target_id_col / lat_col / lon_col: Column names.

    Returns:
        DataFrame with ``source_grid_cell_id``, ``target_hex_id``,
        ``area_weight`` — weights within each source cell sum to 1.0.
    """
    if len(target_hex) == 0:
        return pd.DataFrame(
            columns=["source_grid_cell_id", "target_hex_id", "area_weight"]
        )

    if source_id_col in target_hex.columns:
        assigned = target_hex[source_id_col].to_numpy()
    else:
        assigned = _nearest_source_cell(
            source_grid, target_hex,
            source_id_col=source_id_col, lat_col=lat_col, lon_col=lon_col,
        )

    out = pd.DataFrame(
        {
            "source_grid_cell_id": assigned,
            "target_hex_id": target_hex[target_id_col].to_numpy(),
        }
    )
    # Equal-area hexes => weight is 1 / (children of this source cell).
    counts = out.groupby("source_grid_cell_id")["target_hex_id"].transform("count")
    out["area_weight"] = 1.0 / counts.to_numpy(dtype=np.float64)
    return out
