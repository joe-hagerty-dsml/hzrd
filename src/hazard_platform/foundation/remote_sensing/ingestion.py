"""Observation ingestion / normalization.

Two entry points:

- ``ingest_observation_frame`` — normalize an already-loaded long-format
  observation frame into the canonical schema this framework consumes
  (default flags to 0, derive ``observation_confidence`` from
  ``retrieval_quality`` when absent, stamp sensor/product). This is the
  activated path used by the pipeline and tests.
- ``ingest_raster`` — read a GeoTIFF / COG / NetCDF / HDF5 / Zarr file into an
  observation frame. Still a TODO: it needs rioxarray + real granule files,
  which aren't wired into the foundation layer. Raising rather than faking.
"""

from __future__ import annotations

import pandas as pd

_DEFAULT_QUALITY_CONFIDENCE = {"good": 0.9, "marginal": 0.6, "poor": 0.3}
_FLAG_COLS = ("cloud_flag", "snow_flag", "water_flag", "interpolation_flag")


def ingest_observation_frame(
    df: pd.DataFrame,
    *,
    source_sensor: str,
    source_product: str,
    quality_confidence: dict[str, float] | None = None,
    value_col: str = "observation_value",
) -> pd.DataFrame:
    """Normalize a raw long observation frame into the canonical schema.

    Args:
        df: Frame with at least a cell id, ``date``, ``variable``, ``value_col``.
        source_sensor / source_product: Provenance stamped onto every row.
        quality_confidence: ``retrieval_quality -> confidence`` map used to fill
            ``observation_confidence`` when that column is missing.
        value_col: Name of the observation value column.

    Returns:
        Copy with ``source_sensor`` / ``source_product`` stamped, the four
        ``*_flag`` columns defaulted to 0, and ``observation_confidence``
        populated (from the quality map or defaulted to 1.0).
    """
    qmap = quality_confidence or _DEFAULT_QUALITY_CONFIDENCE
    out = df.copy()
    out["source_sensor"] = source_sensor
    out["source_product"] = source_product
    for flag in _FLAG_COLS:
        if flag not in out.columns:
            out[flag] = 0
        out[flag] = out[flag].fillna(0).astype(int)

    if "observation_confidence" not in out.columns:
        if "retrieval_quality" in out.columns:
            out["observation_confidence"] = (
                out["retrieval_quality"].map(qmap).fillna(0.5)
            )
        else:
            out["observation_confidence"] = 1.0
    return out


def ingest_raster(path: str, *, source_product: str):
    """Read a raster granule into an observation frame (NOT IMPLEMENTED).

    Needs rioxarray + real granule files; deferred until a satellite source is
    wired into the foundation layer. Use ``ingest_observation_frame`` for
    already-loaded data.
    """
    raise NotImplementedError(
        "foundation/remote_sensing/ingestion.ingest_raster: TODO — needs "
        "rioxarray + a real granule; use ingest_observation_frame for "
        "already-loaded long frames"
    )
