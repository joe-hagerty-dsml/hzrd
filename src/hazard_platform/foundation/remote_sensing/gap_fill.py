"""Gap-filling helpers.

Fill NaN observations left behind by QA masking. Both helpers set
``interpolation_flag = 1`` on any row whose value they fill, so provenance of
synthetic values is never lost.

- ``fill_temporal_gaps``: per cell+variable, interpolate along the date axis
  (``nearest_temporal`` / ``linear`` / ``forward``).
- ``fill_spatial_gaps``: per date+variable, fill a cell with NaN from its
  nearest cells that *do* have a value (inverse-distance weighting).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_TEMPORAL_METHODS = ("nearest_temporal", "linear", "forward")


def fill_temporal_gaps(
    data: pd.DataFrame,
    *,
    method: str = "nearest_temporal",
    value_col: str = "observation_value",
    date_col: str = "date",
    group_cols: tuple[str, ...] = ("h3_index_res9", "variable"),
) -> pd.DataFrame:
    """Interpolate NaN ``value_col`` entries along the date axis per stream.

    Returns a copy with gaps filled where possible and ``interpolation_flag``
    set to 1 on filled rows. Leading/trailing gaps that interpolation can't
    reach stay NaN.
    """
    if method not in _TEMPORAL_METHODS:
        raise ValueError(f"method must be one of {_TEMPORAL_METHODS}; got {method!r}")
    if len(data) == 0:
        return data.copy()

    out = data.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    if "interpolation_flag" not in out.columns:
        out["interpolation_flag"] = 0
    was_na = out[value_col].isna()

    def _fill(group: pd.DataFrame) -> pd.DataFrame:
        g = group.sort_values(date_col)
        s = g[value_col]
        if method == "forward":
            filled = s.ffill()
        elif method == "linear":
            filled = s.interpolate(method="linear", limit_area="inside")
        else:  # nearest_temporal
            filled = s.interpolate(method="nearest", limit_area="inside")
        g[value_col] = filled
        return g

    out = (
        out.groupby(list(group_cols), group_keys=False)[out.columns.tolist()]
        .apply(_fill)
    )
    newly_filled = was_na & out[value_col].notna()
    out.loc[newly_filled, "interpolation_flag"] = 1
    return out


def fill_spatial_gaps(
    data: pd.DataFrame,
    *,
    method: str = "inverse_distance",
    value_col: str = "observation_value",
    date_col: str = "date",
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    k: int = 4,
    power: float = 2.0,
) -> pd.DataFrame:
    """Fill NaN cells from nearby valued cells per date+variable via IDW.

    Args:
        data: Long observation frame with centroids + ``value_col``.
        method: Only ``inverse_distance`` is supported.
        k: Number of nearest valued neighbours to weight.
        power: IDW exponent (higher = more local).

    Returns:
        Copy with spatial gaps filled and ``interpolation_flag`` set on fills.
    """
    if method != "inverse_distance":
        raise ValueError(f"only 'inverse_distance' is supported; got {method!r}")
    if len(data) == 0:
        return data.copy()

    from scipy.spatial import cKDTree

    out = data.copy()
    if "interpolation_flag" not in out.columns:
        out["interpolation_flag"] = 0

    for _, idx in out.groupby([date_col, "variable"]).groups.items():
        block = out.loc[idx]
        have = block[value_col].notna()
        if have.all() or not have.any():
            continue
        src = block.loc[have]
        tgt = block.loc[~have]
        tree = cKDTree(src[[lon_col, lat_col]].to_numpy(dtype=np.float64))
        kk = min(k, len(src))
        dist, nbr = tree.query(tgt[[lon_col, lat_col]].to_numpy(dtype=np.float64), k=kk)
        dist = np.atleast_2d(dist.T).T.reshape(len(tgt), kk)
        nbr = np.atleast_2d(nbr.T).T.reshape(len(tgt), kk)
        src_vals = src[value_col].to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore"):
            w = 1.0 / np.power(dist, power)
        w[~np.isfinite(w)] = 1e12  # exact coincidence -> dominate
        filled = (w * src_vals[nbr]).sum(axis=1) / w.sum(axis=1)
        out.loc[tgt.index, value_col] = filled
        out.loc[tgt.index, "interpolation_flag"] = 1
    return out
