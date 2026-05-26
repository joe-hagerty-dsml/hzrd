"""Source -> hex downscaling.

Three resampling methods are implemented:

- ``nearest`` — each hex takes the value of its nearest source cell. Because
  every child of a source cell receives the identical source value, the
  area-weighted *mean* over the children equals the source value: nearest is
  the mass-conserving choice (see :mod:`.conservation`).
- ``bilinear`` — :func:`scipy.interpolate.griddata` linear interpolation over
  the source centroids, with a nearest fallback for hexes outside the source
  convex hull. Smoother but not exactly conserving; the departure is reported
  in ``foundation.resolution_downscaling_quality_summary``.
- ``lapse_rate`` — a ``bilinear`` base plus an elevation lapse correction
  ``lapse_rate_c_per_m * (elev_hex - elev_source)``; for temperature fields
  where both frames carry ``elevation_m``.

``topographic`` and ``terrain_exposure`` corrections are intentionally *not*
implemented yet: they require a real high-resolution DEM / terrain-exposure
source that is not wired into the foundation layer, and faking them would be
worse than a clear error. They raise ``NotImplementedError`` with a TODO.

Every method returns a frame carrying the matched ``source_grid_cell_id`` and
``source_value`` so the pipeline can compute conservation residuals and
downscaling RMSE/bias without recomputing the assignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Environmental lapse rate (deg C per metre of elevation gain).
DEFAULT_LAPSE_RATE_C_PER_M = -0.0065

_IMPLEMENTED = ("nearest", "bilinear", "lapse_rate")
_DEFERRED = ("topographic", "terrain_exposure")


def _nearest_index(source_df, target_hex_df, lat_col, lon_col) -> np.ndarray:
    """Index of the nearest source row for each target hex (KD-tree, O(n log n))."""
    from scipy.spatial import cKDTree

    s_pts = np.column_stack(
        [source_df[lon_col].to_numpy(dtype=np.float64),
         source_df[lat_col].to_numpy(dtype=np.float64)]
    )
    t_pts = np.column_stack(
        [target_hex_df[lon_col].to_numpy(dtype=np.float64),
         target_hex_df[lat_col].to_numpy(dtype=np.float64)]
    )
    _, idx = cKDTree(s_pts).query(t_pts, k=1)
    return idx


def downscale_to_hex(
    source_df: pd.DataFrame,
    *,
    source_resolution_m: float,
    target_hex_df: pd.DataFrame,
    variable: str,
    method: str = "bilinear",
    source_id_col: str = "grid_cell_id",
    target_id_col: str = "h3_index_res9",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    elevation_col: str = "elevation_m",
    lapse_rate_c_per_m: float = DEFAULT_LAPSE_RATE_C_PER_M,
) -> pd.DataFrame:
    """Downscale ``variable`` from a coarse source frame onto hex centroids.

    Args:
        source_df: Coarse frame with ``source_id_col``, centroid lat/lon, and
            ``variable``. For ``lapse_rate`` also needs ``elevation_col``.
        source_resolution_m: Native source resolution (metres); recorded for
            provenance, not used in the math.
        target_hex_df: Fine frame with ``target_id_col`` + centroid lat/lon
            (and ``elevation_col`` for ``lapse_rate``).
        variable: Value column on ``source_df``.
        method: One of ``nearest`` / ``bilinear`` / ``lapse_rate``.

    Returns:
        DataFrame with ``target_id_col``, ``source_grid_cell_id``,
        ``source_value``, and ``variable`` (the downscaled value).

    Raises:
        ValueError: for an unknown method.
        NotImplementedError: for the deferred ``topographic`` /
            ``terrain_exposure`` methods.
    """
    if method in _DEFERRED:
        raise NotImplementedError(
            f"downscale method {method!r} needs a real high-resolution DEM / "
            "terrain-exposure source wired in (Phase 5c TODO); "
            f"implemented methods are {_IMPLEMENTED}"
        )
    if method not in _IMPLEMENTED:
        raise ValueError(f"method must be one of {_IMPLEMENTED}; got {method!r}")
    if len(target_hex_df) == 0:
        return pd.DataFrame(
            columns=[target_id_col, "source_grid_cell_id", "source_value", variable]
        )

    nearest_idx = _nearest_index(source_df, target_hex_df, lat_col, lon_col)
    src_vals = source_df[variable].to_numpy(dtype=np.float64)
    src_ids = source_df[source_id_col].to_numpy()
    matched_source_value = src_vals[nearest_idx]
    matched_source_id = src_ids[nearest_idx]

    if method == "nearest":
        downscaled = matched_source_value.copy()
    else:  # bilinear base (also the base for lapse_rate)
        from scipy.interpolate import griddata

        pts = np.column_stack(
            [source_df[lon_col].to_numpy(dtype=np.float64),
             source_df[lat_col].to_numpy(dtype=np.float64)]
        )
        tgt = np.column_stack(
            [target_hex_df[lon_col].to_numpy(dtype=np.float64),
             target_hex_df[lat_col].to_numpy(dtype=np.float64)]
        )
        downscaled = griddata(pts, src_vals, tgt, method="linear")
        # Outside the convex hull griddata returns NaN — fall back to nearest.
        nan_mask = np.isnan(downscaled)
        downscaled[nan_mask] = matched_source_value[nan_mask]

    if method == "lapse_rate":
        if elevation_col not in source_df.columns or elevation_col not in target_hex_df.columns:
            raise ValueError(
                f"lapse_rate downscaling needs {elevation_col!r} on both frames"
            )
        src_elev = source_df[elevation_col].to_numpy(dtype=np.float64)[nearest_idx]
        hex_elev = target_hex_df[elevation_col].to_numpy(dtype=np.float64)
        downscaled = downscaled + lapse_rate_c_per_m * (hex_elev - src_elev)

    return pd.DataFrame(
        {
            target_id_col: target_hex_df[target_id_col].to_numpy(),
            "source_grid_cell_id": matched_source_id,
            "source_value": matched_source_value,
            variable: downscaled,
        }
    )
