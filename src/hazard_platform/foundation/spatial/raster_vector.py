"""Raster-vector harmonization (skeleton).

TODO: implement bilinear / area-weighted continuous resampling and
modal categorical resampling when remote-sensing ingestion lands.
"""

from __future__ import annotations


def sample_raster_to_hex(raster_path, hex_df, *, method: str = "bilinear"):
    """Sample a raster at hex centroids, with the requested resampling."""
    raise NotImplementedError("foundation/spatial/raster_vector.sample_raster_to_hex: TODO")


def aggregate_raster_to_polygon(raster_path, polygon_df, *, method: str = "area_weighted_mean"):
    """Area-weighted aggregate of raster cells covered by each polygon."""
    raise NotImplementedError("foundation/spatial/raster_vector.aggregate_raster_to_polygon: TODO")
