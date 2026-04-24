"""Pure-numpy kernels for the Terrain Exposure and Shelter engine."""

from __future__ import annotations

import numpy as np


def slope_from_dem(elevation: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Compute slope (degrees) from a DEM grid."""
    raise NotImplementedError


def aspect_from_dem(elevation: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Compute aspect (degrees, 0-360) from a DEM grid."""
    raise NotImplementedError


def topographic_wetness_index(
    flow_accumulation: np.ndarray,
    slope_rad: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Compute TWI = ln(FA / tan(slope + epsilon))."""
    raise NotImplementedError


def roughness_length(land_cover_class: np.ndarray) -> np.ndarray:
    """Map land-cover class to aerodynamic roughness length z0 (meters)."""
    raise NotImplementedError


def wind_exposure(
    slope: np.ndarray,
    aspect: np.ndarray,
    land_cover: np.ndarray,
    coastal_exposure: np.ndarray,
) -> np.ndarray:
    """Aggregate directional wind exposure in [0, 1]."""
    raise NotImplementedError


def wind_shelter(wind_exposure_arr: np.ndarray) -> np.ndarray:
    """Bounded complement of wind exposure in [0, 1]."""
    raise NotImplementedError


def solar_exposure(
    slope: np.ndarray,
    aspect: np.ndarray,
    latitude: np.ndarray,
    radiation_support: np.ndarray | None,
) -> np.ndarray:
    """Slope/aspect/latitude-driven solar exposure in [0, 1]."""
    raise NotImplementedError


def coastal_exposure(distance_to_coast_km: np.ndarray, lam: float) -> np.ndarray:
    """exp(-lam * distance_to_coast_km) bounded in [0, 1]."""
    raise NotImplementedError
