"""Hex -> polygon (or coarser hex) upscaling.

Aggregates a fine-resolution variable up to a coarser unit (polygon or coarse
hex). This module owns only the *aggregation math*; resolving which hex falls
in which polygon is the spatial framework's job
(:func:`hazard_platform.foundation.spatial.overlay_membership`). Callers pass a
``hex_df`` that already carries a grouping-id column plus, optionally, an
``area_weight`` column for area-weighted means.

Supported ``agg_method`` values:
    ``mean`` / ``sum`` / ``max`` / ``min`` — plain reductions.
    ``area_weighted_mean`` — ``sum(w * v) / sum(w)`` using ``weight_col``
        (equal weights if the column is absent).
    ``modal`` — most frequent value, for categorical fields.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_METHODS = ("mean", "sum", "max", "min", "area_weighted_mean", "modal")


def _modal(values: pd.Series):
    vals, counts = np.unique(values.to_numpy(), return_counts=True)
    return vals[counts.argmax()]


def aggregate_to_polygon(
    hex_df: pd.DataFrame,
    *,
    variable: str,
    agg_method: str = "mean",
    group_col: str = "polygon_id",
    weight_col: str = "area_weight",
) -> pd.DataFrame:
    """Aggregate ``variable`` from hexes up to ``group_col`` units.

    Args:
        hex_df: Frame with ``group_col`` + ``variable`` (and ``weight_col``
            for ``area_weighted_mean``).
        variable: Value column to aggregate.
        agg_method: One of the supported methods above.
        group_col: Grouping id (polygon id / coarse hex id).
        weight_col: Weight column for ``area_weighted_mean``.

    Returns:
        DataFrame with ``group_col``, the aggregated ``variable``, and
        ``source_count`` (number of hexes per group).

    Raises:
        ValueError: for an unknown ``agg_method``.
    """
    if agg_method not in _METHODS:
        raise ValueError(f"agg_method must be one of {_METHODS}; got {agg_method!r}")
    if len(hex_df) == 0:
        return pd.DataFrame(columns=[group_col, variable, "source_count"])

    grouped = hex_df.groupby(group_col)

    if agg_method == "area_weighted_mean":
        if weight_col in hex_df.columns:
            def _wmean(g: pd.DataFrame) -> float:
                w = g[weight_col].to_numpy(dtype=np.float64)
                v = g[variable].to_numpy(dtype=np.float64)
                wsum = w.sum()
                return float(np.dot(w, v) / wsum) if wsum != 0 else float("nan")

            agg = grouped.apply(_wmean, include_groups=False)
        else:
            agg = grouped[variable].mean()
    elif agg_method == "modal":
        agg = grouped[variable].apply(_modal)
    else:
        agg = getattr(grouped[variable], agg_method)()

    counts = grouped[variable].size()
    return pd.DataFrame(
        {
            group_col: agg.index.to_numpy(),
            variable: agg.to_numpy(),
            "source_count": counts.to_numpy(),
        }
    )
