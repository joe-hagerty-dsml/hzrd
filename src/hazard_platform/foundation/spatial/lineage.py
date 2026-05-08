"""Spatial lineage helpers (skeleton).

TODO: implement helpers that stamp source_crs, target_crs,
spatial_resolution_m, transform_method, and quality_flag on every
spatial-derived output.
"""

from __future__ import annotations


def stamp_lineage(df, *, source_crs: str, target_crs: str, resolution_m: float, method: str, quality_flag: str):
    """Append the canonical spatial-lineage columns to ``df``."""
    raise NotImplementedError("foundation/spatial/lineage.stamp_lineage: TODO")
