"""Spatial Topology and Geometry Framework (Level 1A).

Centralizes CRS handling, polygon overlays, neighbor topology, distance
transforms, raster-vector harmonization, and spatial lineage for every
Level 2 engine and Level 3 hazard model.

Phase 5a (2026-05-21): kernels activated. The 15 ``foundation.spatial_*``
tables are now produced by :class:`SpatialFrameworkPipeline`. Heavyweight
inputs (real coast polygons, service-territory shapefiles) remain wired
in at job-script level rather than being mocked here.
"""

from __future__ import annotations

from hazard_platform.foundation.spatial import contracts as _contracts  # noqa: F401
from hazard_platform.foundation.spatial.config import SpatialFrameworkConfig
from hazard_platform.foundation.spatial.crs import (
    reproject_geometry,
    reproject_raster,
    transform_coords,
)
from hazard_platform.foundation.spatial.distance import (
    distance_to_features,
    distance_to_many,
)
from hazard_platform.foundation.spatial.geometry import (
    is_valid,
    make_valid,
    repair_geometry_series,
    validity_reason,
)
from hazard_platform.foundation.spatial.lineage import LINEAGE_COLUMNS, stamp_lineage
from hazard_platform.foundation.spatial.neighbors import (
    downslope_neighbors,
    downslope_weights,
    upwind_neighbors,
)
from hazard_platform.foundation.spatial.overlays import (
    VALID_MODES as OVERLAY_MODES,
    filter_by_polygon,
    overlay_membership,
)
from hazard_platform.foundation.spatial.pipeline import SpatialFrameworkPipeline
from hazard_platform.foundation.spatial.raster_vector import (
    aggregate_raster_to_polygon,
    sample_raster_to_hex,
)
from hazard_platform.foundation.spatial.topology import (
    build_grid_neighbor_graph,
    build_hex_neighbor_graph,
)
from hazard_platform.foundation.spatial.validation import (
    validate_canonical_grid,
    validate_canonical_hex,
)

__all__ = [
    "LINEAGE_COLUMNS",
    "OVERLAY_MODES",
    "SpatialFrameworkConfig",
    "SpatialFrameworkPipeline",
    "aggregate_raster_to_polygon",
    "build_grid_neighbor_graph",
    "build_hex_neighbor_graph",
    "distance_to_features",
    "distance_to_many",
    "downslope_neighbors",
    "downslope_weights",
    "filter_by_polygon",
    "is_valid",
    "make_valid",
    "overlay_membership",
    "repair_geometry_series",
    "reproject_geometry",
    "reproject_raster",
    "sample_raster_to_hex",
    "stamp_lineage",
    "transform_coords",
    "upwind_neighbors",
    "validate_canonical_grid",
    "validate_canonical_hex",
    "validity_reason",
]
