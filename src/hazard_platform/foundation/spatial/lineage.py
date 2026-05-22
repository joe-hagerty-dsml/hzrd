"""Spatial lineage helpers.

Stamps the canonical spatial-provenance columns on any DataFrame derived
from a spatial transform: ``source_crs``, ``target_crs``, ``spatial_resolution_m``,
``transform_method``, ``spatial_quality_flag``.

These columns are *additive* — they sit alongside whatever per-row metadata
``canonical_metadata_columns`` already provided. Engines that perform a
reprojection / resampling / overlay should call this before returning their
table.
"""

from __future__ import annotations

import pandas as pd

LINEAGE_COLUMNS = (
    "source_crs",
    "target_crs",
    "spatial_resolution_m",
    "transform_method",
    "spatial_quality_flag",
)


def stamp_lineage(
    df: pd.DataFrame,
    *,
    source_crs: str,
    target_crs: str,
    resolution_m: float,
    method: str,
    quality_flag: str = "ok",
    overwrite: bool = False,
) -> pd.DataFrame:
    """Append the canonical spatial-lineage columns to ``df``.

    Args:
        df: Frame to stamp. Returned with the same row order.
        source_crs: CRS of the input geometry / coordinates.
        target_crs: CRS of the output geometry / coordinates.
        resolution_m: Approx. ground resolution (metres) of the spatial step.
        method: Free-text transform name (``"bilinear"``, ``"area_weighted_mean"``,
            ``"centroid_within"``, ``"sjoin_nearest"``, etc.).
        quality_flag: ``"ok"`` / ``"degraded"`` / ``"failed"``. ``stamp_lineage``
            never derives this — caller decides based on its own QA checks.
        overwrite: If False (default), refuse to clobber pre-existing lineage
            columns to avoid silent provenance loss; raises ``ValueError``.

    Returns:
        A new DataFrame with the lineage columns appended.
    """
    result = df.copy()
    existing = [c for c in LINEAGE_COLUMNS if c in result.columns]
    if existing and not overwrite:
        raise ValueError(
            f"Refusing to overwrite existing lineage columns {existing}; "
            f"pass overwrite=True to replace."
        )
    result["source_crs"] = source_crs
    result["target_crs"] = target_crs
    result["spatial_resolution_m"] = float(resolution_m)
    result["transform_method"] = method
    result["spatial_quality_flag"] = quality_flag
    return result
