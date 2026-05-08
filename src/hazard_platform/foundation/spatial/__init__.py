"""Spatial Topology and Geometry Framework (Level 1A) — SKELETON.

Centralizes CRS handling, canonical grids, hex bins, raster-vector
harmonization, polygon overlays, neighbor topology, and distance
transforms for every Level 2 engine and Level 3 hazard model.

Status: SKELETON. Module signatures and table contracts are stable;
implementations raise ``NotImplementedError`` with TODO markers. See
``docs/architecture/foundational_engines.md`` for the spec.

Triggering condition for fleshing out: when the first Level 2 engine
needs polygon filtering or neighbor-graph topology that cannot be
satisfied by the existing ``hazard_platform.spatial`` package.
"""

from __future__ import annotations

from hazard_platform.foundation.spatial import contracts as _contracts  # noqa: F401  (registration side effect)
from hazard_platform.foundation.spatial.config import SpatialFrameworkConfig

__all__ = ["SpatialFrameworkConfig"]
