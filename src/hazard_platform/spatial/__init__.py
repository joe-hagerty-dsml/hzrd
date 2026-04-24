"""Spatial utilities for H3 grid generation, CRS transformation, and harmonization."""

from hazard_platform.spatial.domain import build_domain_grid
from hazard_platform.spatial.gridmet import (
    assign_h3_to_gridmet,
    build_h3_to_gridmet_crosswalk,
    generate_gridmet_cells,
)
from hazard_platform.spatial.h3_utils import (
    generate_h3_cells,
    h3_cell_area_km2,
    lat_lon_to_h3,
)
from hazard_platform.spatial.harmonize import aggregate_to_h3, snap_points_to_h3

__all__ = [
    "aggregate_to_h3",
    "assign_h3_to_gridmet",
    "build_domain_grid",
    "build_h3_to_gridmet_crosswalk",
    "generate_gridmet_cells",
    "generate_h3_cells",
    "h3_cell_area_km2",
    "lat_lon_to_h3",
    "snap_points_to_h3",
]
