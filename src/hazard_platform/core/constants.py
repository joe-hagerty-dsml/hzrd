"""Shared scalar constants used across the platform."""

from __future__ import annotations

EARTH_RADIUS_M: float = 6_371_008.8  # mean Earth radius (IUGG)
SECONDS_PER_HOUR: int = 3600
SECONDS_PER_DAY: int = 86_400
HOURS_PER_DAY: int = 24
DAYS_PER_YEAR: int = 365

# Canonical CRS used for storage in every Delta table.
CANONICAL_STORAGE_CRS: str = "EPSG:4326"

# Default null-fraction tolerances for QA. Engines may override per column.
DEFAULT_MAX_NULL_FRACTION: float = 0.05
