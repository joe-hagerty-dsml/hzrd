"""Distance-transform helpers (skeleton).

TODO: implement nearest-feature distance to coastline, open water,
streams using geopandas.sjoin_nearest when these inputs are wired into
the silver layer.
"""

from __future__ import annotations


def distance_to_features(grid_df, features_df, *, feature_kind: str):
    """Per-cell nearest-feature distance, in metres."""
    raise NotImplementedError(f"foundation/spatial/distance.distance_to_features({feature_kind}): TODO")
