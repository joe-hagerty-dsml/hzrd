"""Atmospheric corrosivity in absolute units (ISO 9223 dose-response)."""

from __future__ import annotations

from hazard_platform.foundation.corrosivity.kernels import (
    ABOVE_RANGE,
    CATEGORY_UPPER_BOUNDS_UM_YR,
    corrosivity_category,
    first_year_rate_um_yr,
)

__all__ = [
    "ABOVE_RANGE",
    "CATEGORY_UPPER_BOUNDS_UM_YR",
    "corrosivity_category",
    "first_year_rate_um_yr",
]
