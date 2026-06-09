"""Real-data source readers (gridMET, DEM, NLCD, SSURGO, ...).

Each reader is a thin wrapper that fetches authoritative source data over
HTTP/THREDDS/STAC, caches it under ``HZRD_CACHE_DIR`` (the Docker cache
volume by default), and returns canonical pandas frames the foundation
engines can consume directly. Readers operate on a state bounding box +
date range; spatial subsetting happens server-side where the source
supports it (THREDDS / STAC bbox).
"""

from __future__ import annotations

from hazard_platform.sources.base import SourceReader
from hazard_platform.sources.cache import SourceCache, default_cache_dir
from hazard_platform.sources.gridmet import GRIDMET_VARIABLES, GridMETReader

__all__ = [
    "GRIDMET_VARIABLES",
    "GridMETReader",
    "SourceCache",
    "SourceReader",
    "default_cache_dir",
]
