"""Observation and Remote Sensing Fusion Framework (Level 1D) — SKELETON.

Satellite ingestion, QA masks, compositing, gap fill, and observation
fusion. Status: SKELETON; signatures stable, implementations raise
``NotImplementedError`` with TODO markers. Source list (GRIDMET, PRISM,
ERA5/ERA5-Land, GFS/GEFS, SMAP, MODIS, Landsat, Sentinel-1/2, NLCD,
SSURGO, NHD, NADP) lives in the spec, not in this package.
"""

from __future__ import annotations

from hazard_platform.foundation.remote_sensing import contracts as _contracts  # noqa: F401
from hazard_platform.foundation.remote_sensing.config import (
    RemoteSensingFrameworkConfig,
)

__all__ = ["RemoteSensingFrameworkConfig"]
