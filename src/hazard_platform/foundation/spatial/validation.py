"""Validation helpers for canonical spatial inputs.

Cheap schema + bounds checks so any engine consuming a domain grid or hex
table fails fast with a clear error rather than producing silently-wrong
spatial outputs.
"""

from __future__ import annotations

import pandas as pd

_REQUIRED_GRID_COLUMNS = ("grid_cell_id", "grid_row", "grid_col", "centroid_lat", "centroid_lon")
_REQUIRED_HEX_COLUMNS = ("h3_index_res9", "centroid_lat", "centroid_lon")


def validate_canonical_grid(grid_df: pd.DataFrame) -> None:
    """Validate a 4km grid frame in place. Raises ``ValueError`` on failure."""
    missing = [c for c in _REQUIRED_GRID_COLUMNS if c not in grid_df.columns]
    if missing:
        raise ValueError(f"canonical grid frame missing columns: {missing}")
    if grid_df["grid_cell_id"].is_unique is False:
        raise ValueError("grid_cell_id values must be unique")
    if not grid_df["centroid_lat"].between(-90, 90).all():
        raise ValueError("centroid_lat outside [-90, 90]")
    if not grid_df["centroid_lon"].between(-180, 180).all():
        raise ValueError("centroid_lon outside [-180, 180]")


def validate_canonical_hex(hex_df: pd.DataFrame) -> None:
    """Validate an H3 res-9 frame in place. Raises ``ValueError`` on failure."""
    missing = [c for c in _REQUIRED_HEX_COLUMNS if c not in hex_df.columns]
    if missing:
        raise ValueError(f"canonical hex frame missing columns: {missing}")
    if hex_df["h3_index_res9"].is_unique is False:
        raise ValueError("h3_index_res9 values must be unique")
    if not hex_df["centroid_lat"].between(-90, 90).all():
        raise ValueError("centroid_lat outside [-90, 90]")
    if not hex_df["centroid_lon"].between(-180, 180).all():
        raise ValueError("centroid_lon outside [-180, 180]")
