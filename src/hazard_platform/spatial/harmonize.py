"""Spatial harmonization: snapping point data to H3 grid cells."""

from __future__ import annotations

import h3
import pandas as pd

from hazard_platform.spatial.h3_utils import add_parent_indices, lat_lon_to_h3


def snap_points_to_h3(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    resolution: int = 9,
    parent_resolutions: list[int] | None = None,
) -> pd.DataFrame:
    """Snap point coordinates to H3 cell indices.

    Adds h3_index_res9, centroid_lat, centroid_lon, and parent resolution columns.

    Args:
        df: DataFrame with latitude and longitude columns.
        lat_col: Name of the latitude column.
        lon_col: Name of the longitude column.
        resolution: Target H3 resolution.
        parent_resolutions: Parent resolutions for hierarchical indices.

    Returns:
        DataFrame with H3 index columns added, original lat/lon columns removed.
    """
    if parent_resolutions is None:
        parent_resolutions = [7, 8]

    result = df.copy()

    result["h3_index_res9"] = [
        lat_lon_to_h3(lat, lon, resolution)
        for lat, lon in zip(result[lat_col], result[lon_col])
    ]

    result["centroid_lat"] = result["h3_index_res9"].apply(
        lambda idx: h3.cell_to_latlng(idx)[0]
    )
    result["centroid_lon"] = result["h3_index_res9"].apply(
        lambda idx: h3.cell_to_latlng(idx)[1]
    )

    result = add_parent_indices(
        result, child_col="h3_index_res9", parent_resolutions=parent_resolutions
    )

    result = result.drop(columns=[lat_col, lon_col], errors="ignore")
    return result


def aggregate_to_h3(
    df: pd.DataFrame,
    value_cols: list[str],
    agg_func: str = "mean",
    group_col: str = "h3_index_res9",
) -> pd.DataFrame:
    """Aggregate point data to H3 cells using a specified function.

    When multiple points fall within the same H3 cell, aggregate their values.

    Args:
        df: DataFrame with H3 index and value columns.
        value_cols: Columns to aggregate.
        agg_func: Aggregation function name ('mean', 'median', 'max', 'min', 'first').
        group_col: Column to group by.

    Returns:
        DataFrame with one row per H3 cell, aggregated values.
    """
    meta_cols = [c for c in df.columns if c not in value_cols and c != group_col]
    keep_cols = [c for c in meta_cols if c.startswith("h3_") or c.startswith("centroid_")]

    agg_dict: dict[str, str] = {col: agg_func for col in value_cols}
    for col in keep_cols:
        agg_dict[col] = "first"

    return df.groupby(group_col, as_index=False).agg(agg_dict)
