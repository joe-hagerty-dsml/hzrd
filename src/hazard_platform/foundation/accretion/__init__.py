"""Ice accretion in absolute physical units (Jones freezing-rain model)."""

from __future__ import annotations

from hazard_platform.foundation.accretion.kernels import (
    DEFAULT_ACCRETION_HOURS,
    ICE_DENSITY_KG_M3,
    ICE_DENSITY_RELATIVE,
    accumulate_radial_ice_mm,
    equivalent_radial_ice_mm,
    ice_load_kg_m,
    liquid_water_content_g_m3,
    sleeve_collection_efficiency,
    sleeve_persistence_days,
    snow_sleeve_load_kg_m2,
)

__all__ = [
    "DEFAULT_ACCRETION_HOURS",
    "ICE_DENSITY_KG_M3",
    "ICE_DENSITY_RELATIVE",
    "accumulate_radial_ice_mm",
    "equivalent_radial_ice_mm",
    "ice_load_kg_m",
    "liquid_water_content_g_m3",
    "sleeve_collection_efficiency",
    "sleeve_persistence_days",
    "snow_sleeve_load_kg_m2",
]
