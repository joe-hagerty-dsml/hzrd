"""Polygon overlay / spatial-filter helpers (skeleton).

TODO: implement intersects / contains / centroid-within / buffered-intersects
modes against geopandas when service territory + feeder filtering lands.
"""

from __future__ import annotations


def overlay_membership(grid_df, polygon_df, *, polygon_id_col: str, mode: str = "centroid_within"):
    """Return a (cell_id, polygon_id) membership table for the requested mode."""
    raise NotImplementedError("foundation/spatial/overlays.overlay_membership: TODO")


def filter_by_polygon(grid_df, polygon_df, *, mode: str = "centroid_within"):
    """Return ``grid_df`` rows whose cells lie inside the polygon set."""
    raise NotImplementedError("foundation/spatial/overlays.filter_by_polygon: TODO")
