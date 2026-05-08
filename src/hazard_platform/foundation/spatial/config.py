"""Config for the Spatial Topology and Geometry Framework (skeleton)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SpatialFrameworkConfig(BaseModel):
    """Defaults for CRS, canonical grids, and overlay behavior."""

    storage_crs: str = Field(default="EPSG:4326")
    projected_crs_ri: str = Field(default="EPSG:32619")
    projected_crs_conus_default: str = Field(default="EPSG:5070")
    canonical_grid_resolution_m: int = Field(default=4000)
    canonical_hex_resolution_m: int = Field(default=70)
    polygon_overlay_mode: str = Field(default="centroid_within")
    framework_version: str = Field(default="0.1.0-skeleton")
