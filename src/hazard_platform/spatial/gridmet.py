"""GridMET-compatible 4km rectilinear grid generation and crosswalk.

gridMET uses a 1/24-degree (~4.167 km) rectilinear grid aligned to the
CONUS gridMET master grid. This module generates grid cells for a given
bounding box and maps H3 hex cells to their enclosing grid cells.

Grid cell IDs use the format: g4k_{ROW}_{COL} where ROW and COL are
zero-indexed from the CONUS gridMET origin.

Reference: https://www.climatologylab.org/gridmet.html
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from hazard_platform.config.models import BoundingBox

logger = logging.getLogger(__name__)

# gridMET master grid parameters
GRIDMET_RESOLUTION_DEG: float = 1.0 / 24.0  # ~4.167 km at mid-latitudes
GRIDMET_ORIGIN_LAT: float = 25.0  # Southern extent of CONUS grid
GRIDMET_ORIGIN_LON: float = -125.0  # Western extent of CONUS grid


def _lat_to_row(lat: float) -> int:
    """Convert latitude to gridMET row index."""
    return int(math.floor((lat - GRIDMET_ORIGIN_LAT) / GRIDMET_RESOLUTION_DEG))


def _lon_to_col(lon: float) -> int:
    """Convert longitude to gridMET column index."""
    return int(math.floor((lon - GRIDMET_ORIGIN_LON) / GRIDMET_RESOLUTION_DEG))


def _row_to_center_lat(row: int) -> float:
    """Convert row index to cell center latitude."""
    return GRIDMET_ORIGIN_LAT + row * GRIDMET_RESOLUTION_DEG + GRIDMET_RESOLUTION_DEG / 2


def _col_to_center_lon(col: int) -> float:
    """Convert column index to cell center longitude."""
    return GRIDMET_ORIGIN_LON + col * GRIDMET_RESOLUTION_DEG + GRIDMET_RESOLUTION_DEG / 2


def generate_gridmet_cells(bbox: BoundingBox) -> pd.DataFrame:
    """Generate gridMET-compatible 1/24-degree rectilinear grid cells.

    Produces all grid cells whose centers fall within or overlap the
    bounding box, with a one-cell buffer.

    Args:
        bbox: Geographic bounding box (WGS84).

    Returns:
        DataFrame with columns:
            grid_cell_id: Unique cell identifier (g4k_ROW_COL).
            grid_row: Row index in CONUS master grid.
            grid_col: Column index in CONUS master grid.
            grid_center_lat: Cell center latitude.
            grid_center_lon: Cell center longitude.
    """
    row_min = _lat_to_row(bbox.min_lat) - 1
    row_max = _lat_to_row(bbox.max_lat) + 1
    col_min = _lon_to_col(bbox.min_lon) - 1
    col_max = _lon_to_col(bbox.max_lon) + 1

    records = []
    for row in range(row_min, row_max + 1):
        for col in range(col_min, col_max + 1):
            center_lat = _row_to_center_lat(row)
            center_lon = _col_to_center_lon(col)
            records.append({
                "grid_cell_id": f"g4k_{row}_{col}",
                "grid_row": row,
                "grid_col": col,
                "grid_center_lat": round(center_lat, 6),
                "grid_center_lon": round(center_lon, 6),
            })

    logger.info(
        "Generated %d gridMET cells (rows %d-%d, cols %d-%d)",
        len(records), row_min, row_max, col_min, col_max,
    )
    return pd.DataFrame(records)


def assign_h3_to_gridmet(
    h3_grid: pd.DataFrame,
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
) -> pd.Series:
    """Assign each H3 cell to its enclosing gridMET cell.

    Uses the H3 cell centroid to determine which 1/24-degree
    rectilinear cell it falls within. This is pure arithmetic
    on lat/lon — no spatial join required.

    Args:
        h3_grid: H3 grid DataFrame with centroid coordinates.
        lat_col: Latitude column name.
        lon_col: Longitude column name.

    Returns:
        Series of grid_cell_id values aligned to h3_grid index.
    """
    lats = h3_grid[lat_col].values
    lons = h3_grid[lon_col].values

    rows = np.floor((lats - GRIDMET_ORIGIN_LAT) / GRIDMET_RESOLUTION_DEG).astype(int)
    cols = np.floor((lons - GRIDMET_ORIGIN_LON) / GRIDMET_RESOLUTION_DEG).astype(int)

    grid_ids = [f"g4k_{r}_{c}" for r, c in zip(rows, cols)]
    return pd.Series(grid_ids, index=h3_grid.index, name="grid_cell_id")


def build_h3_to_gridmet_crosswalk(
    h3_grid: pd.DataFrame,
    lat_col: str = "centroid_lat",
    lon_col: str = "centroid_lon",
    h3_col: str = "h3_index_res9",
) -> pd.DataFrame:
    """Build a crosswalk mapping each H3 cell to its gridMET cell.

    Args:
        h3_grid: H3 grid DataFrame.
        lat_col: Latitude column.
        lon_col: Longitude column.
        h3_col: H3 index column.

    Returns:
        DataFrame with columns: h3_index_res9, grid_cell_id.
    """
    grid_ids = assign_h3_to_gridmet(h3_grid, lat_col, lon_col)
    return pd.DataFrame({
        h3_col: h3_grid[h3_col].values,
        "grid_cell_id": grid_ids.values,
    })
