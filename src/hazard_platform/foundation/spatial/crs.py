"""CRS registry and reprojection helpers (skeleton).

TODO: implement against pyproj when first Level 2 engine requires
on-the-fly reprojection.
"""

from __future__ import annotations


def reproject_geometry(geom, *, source_crs: str, target_crs: str):
    """Reproject a single geometry from ``source_crs`` to ``target_crs``."""
    raise NotImplementedError("foundation/spatial/crs.reproject_geometry: TODO")


def reproject_raster(raster_path, *, source_crs: str, target_crs: str, target_resolution_m: float):
    """Reproject a raster file. Returns path to a new raster."""
    raise NotImplementedError("foundation/spatial/crs.reproject_raster: TODO")
