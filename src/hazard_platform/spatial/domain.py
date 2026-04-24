"""Spatial domain management for H3-based gridded analysis."""

from __future__ import annotations

import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.spatial.gridmet import assign_h3_to_gridmet
from hazard_platform.spatial.h3_utils import add_parent_indices, generate_h3_cells


def build_fine_grid(config: DomainConfig, fine_resolution: int = 10) -> pd.DataFrame:
    """Build a fine-resolution H3 grid with parent res-9 index.

    Generates H3 cells at the fine resolution (~70m for res 10) and maps
    each cell to its parent at the canonical resolution 9.

    Args:
        config: Domain configuration specifying extent.
        fine_resolution: H3 resolution for fine grid (default 10).

    Returns:
        DataFrame with columns: h3_index_res10, h3_index_res9,
        centroid_lat, centroid_lon.
    """
    import h3 as h3lib

    grid = generate_h3_cells(config.bounding_box, fine_resolution)
    grid = grid.rename(columns={"h3_index": f"h3_index_res{fine_resolution}"})
    grid["h3_index_res9"] = grid[f"h3_index_res{fine_resolution}"].apply(
        lambda idx: h3lib.cell_to_parent(idx, 9)
    )
    return grid


def build_domain_grid(config: DomainConfig) -> pd.DataFrame:
    """Build the canonical H3 grid for a domain configuration.

    Generates all H3 cells within the domain bounding box and adds parent
    resolution indices.

    Args:
        config: Domain configuration specifying extent and resolution.

    Returns:
        DataFrame with columns: h3_index_res9, centroid_lat, centroid_lon,
        h3_res{N} for each parent resolution.
    """
    grid = generate_h3_cells(config.bounding_box, config.h3_resolution)
    grid = add_parent_indices(
        grid,
        child_col="h3_index",
        parent_resolutions=config.h3_parent_resolutions,
    )
    grid = grid.rename(columns={"h3_index": "h3_index_res9"})

    # Assign gridMET 4km rectilinear cell ID to each hex
    grid["grid_cell_id"] = assign_h3_to_gridmet(grid).values

    return grid
