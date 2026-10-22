"""Pure-numpy kernels for the Terrain Exposure and Shelter engine.

All kernels operate on 1-D numpy arrays and return 1-D numpy arrays. Config
values (lookup tables, weights, prevailing wind direction, etc.) are passed
in explicitly so kernels stay testable without a Pydantic config.
"""

from __future__ import annotations

import numpy as np

# NLCD land/water/wetland class memberships used by categorical kernels.
_NLCD_WATER = frozenset({11})
_NLCD_PERENNIAL_ICE = frozenset({12})
_NLCD_WETLAND = frozenset({90, 95})


def topographic_wetness_index(
    flow_accumulation: np.ndarray,
    slope_deg: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Topographic wetness index TWI = ln(FA / (tan(slope_rad) + epsilon)).

    Args:
        flow_accumulation: Upslope contributing area (arbitrary units).
        slope_deg: Slope in degrees.
        epsilon: Stabilizer added to tan(slope_rad) to avoid division by zero
            on flat cells.

    Returns:
        TWI as a 1-D numpy array of the same shape.
    """
    slope_rad = np.deg2rad(np.asarray(slope_deg, dtype=np.float64))
    denom = np.tan(slope_rad) + epsilon
    numer = np.maximum(np.asarray(flow_accumulation, dtype=np.float64), epsilon)
    return np.log(numer / denom)


def roughness_length(
    nlcd_class: np.ndarray,
    table: dict[int, float],
    default: float,
) -> np.ndarray:
    """Map NLCD class to aerodynamic roughness length z0 (meters).

    Args:
        nlcd_class: Array of NLCD integer class codes.
        table: Mapping from NLCD code to z0.
        default: Value returned for codes missing from ``table``.
    """
    arr = np.asarray(nlcd_class)
    out = np.empty(arr.shape, dtype=np.float64)
    for i, c in enumerate(arr):
        out[i] = table.get(_as_int(c), default)
    return out


def onshore_alignment(
    wind_direction_deg: np.ndarray,
    coast_bearing_deg: np.ndarray,
    *,
    exponent: float = 1.0,
) -> np.ndarray:
    """Fraction of the wind arriving off the water, in ``[0, 1]``.

    ``A = max(cos(theta_wind - theta_coast), 0) ** exponent``

    ``wind_direction_deg`` is the meteorological convention - the bearing
    the wind blows FROM. ``coast_bearing_deg`` is the bearing from the cell
    TO the nearest coast. When they agree the air is arriving off the
    water; when they oppose it has come over land.

    Lives in foundation because it is geometry, not any one hazard's
    physics, and because two hazards now need it: salt spray gates its
    source function with it, and wind gates its coastal amplification.
    The alternative - a second copy - is how this codebase ended up with
    four divergent sigmoids.

    WHAT THE CALLER DOES WITH A ZERO IS NOT THE SAME IN BOTH CASES, and
    that distinction matters more than the formula. For salt spray a zero
    is a hard zero: an offshore gale delivers no salt at all. For wind it
    must NOT be, because an offshore gale is still a gale - it simply gets
    no marine-fetch bonus, so the amplification falls to 1.0 (neutral) and
    never to zero. Gating a wind SPEED on direction is what destroyed the
    tropical cyclone surge term, which hard-zeroed 36 % of its days.
    """
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    wind = np.nan_to_num(np.asarray(wind_direction_deg, dtype=np.float64), nan=0.0)
    coast = np.asarray(coast_bearing_deg, dtype=np.float64)
    delta = np.deg2rad(wind - coast)
    return np.clip(np.maximum(np.cos(delta), 0.0) ** exponent, 0.0, 1.0)


def coastal_exposure(
    distance_to_coast_km: np.ndarray,
    lam_per_km: float,
) -> np.ndarray:
    """Exponential coastal exposure in [0, 1].

    ``coastal_exposure = exp(-lambda * max(distance_to_coast_km, 0))``.
    """
    d = np.maximum(np.asarray(distance_to_coast_km, dtype=np.float64), 0.0)
    return np.clip(np.exp(-lam_per_km * d), 0.0, 1.0)


def solar_exposure(
    slope_deg: np.ndarray,
    aspect_deg: np.ndarray,
    latitude: np.ndarray,
) -> np.ndarray:
    """Analytical proxy for solar exposure in [0, 1].

    Peaks for slopes facing the equator (south in NH, north in SH) tilted at
    approximately the absolute latitude. This is an analytical proxy, not a
    radiative-transfer solver.
    """
    slope_rad = np.deg2rad(np.asarray(slope_deg, dtype=np.float64))
    aspect_rad = np.deg2rad(np.asarray(aspect_deg, dtype=np.float64))
    lat_rad = np.deg2rad(np.asarray(latitude, dtype=np.float64))

    # Preferred azimuth: south (pi) in NH, north (0) in SH.
    preferred_az = np.where(lat_rad >= 0.0, np.pi, 0.0)
    aspect_factor = 0.5 * (1.0 + np.cos(aspect_rad - preferred_az))  # in [0, 1]

    # Tilt factor peaks when slope ~ |latitude|.
    slope_factor = np.cos(slope_rad - np.abs(lat_rad))
    slope_factor = np.clip(slope_factor, 0.0, 1.0)

    return np.clip(aspect_factor * slope_factor, 0.0, 1.0)


def wind_exposure(
    slope_deg: np.ndarray,
    aspect_deg: np.ndarray,
    nlcd_class: np.ndarray,
    coastal_exp: np.ndarray,
    *,
    nlcd_cover_exposure: dict[int, float],
    default_cover_exposure: float,
    prevailing_wind_direction_deg: float,
    w_slope: float,
    w_aspect: float,
    w_cover: float,
    w_coastal: float,
) -> np.ndarray:
    """Aggregate directional wind exposure in [0, 1].

    Combines slope steepness, aspect alignment with the prevailing wind,
    land-cover contribution, and coastal proximity via the supplied blend
    weights.
    """
    slope = np.asarray(slope_deg, dtype=np.float64)
    aspect = np.asarray(aspect_deg, dtype=np.float64)
    coast = np.asarray(coastal_exp, dtype=np.float64)

    slope_factor = np.clip(slope / 45.0, 0.0, 1.0)
    aspect_alignment = 0.5 * (
        1.0 + np.cos(np.deg2rad(aspect - prevailing_wind_direction_deg))
    )

    nlcd_arr = np.asarray(nlcd_class)
    cover_factor = np.empty(nlcd_arr.shape, dtype=np.float64)
    for i, c in enumerate(nlcd_arr):
        cover_factor[i] = nlcd_cover_exposure.get(_as_int(c), default_cover_exposure)

    base = (
        w_slope * slope_factor
        + w_aspect * aspect_alignment
        + w_cover * cover_factor
        + w_coastal * coast
    )
    return np.clip(base, 0.0, 1.0)


def wind_shelter(wind_exposure_arr: np.ndarray) -> np.ndarray:
    """Bounded complement of wind exposure, ``1 - exposure`` clipped to [0, 1]."""
    return np.clip(1.0 - np.asarray(wind_exposure_arr, dtype=np.float64), 0.0, 1.0)


def relief_position(
    elevation: np.ndarray,
    reference_elevation: float | np.ndarray,
    half_range_m: float,
) -> np.ndarray:
    """Normalized elevation relative to ``reference_elevation`` in [-1, 1].

    ``(elevation - reference) / half_range_m``, clipped.
    """
    if half_range_m <= 0:
        raise ValueError("half_range_m must be positive")
    elev = np.asarray(elevation, dtype=np.float64)
    return np.clip((elev - reference_elevation) / half_range_m, -1.0, 1.0)


def land_water_class_from_nlcd(nlcd_class: np.ndarray) -> np.ndarray:
    """Map NLCD class to a coarse land/water/wetland/ice string."""
    arr = np.asarray(nlcd_class)
    out = np.empty(arr.shape, dtype=object)
    for i, c in enumerate(arr):
        c_int = _as_int(c)
        if c_int in _NLCD_WATER:
            out[i] = "water"
        elif c_int in _NLCD_PERENNIAL_ICE:
            out[i] = "ice"
        elif c_int in _NLCD_WETLAND:
            out[i] = "wetland"
        else:
            out[i] = "land"
    return out


def open_water_fraction_from_nlcd(nlcd_class: np.ndarray) -> np.ndarray:
    """Cell open-water fraction (1.0 for NLCD 11, else 0.0)."""
    arr = np.asarray(nlcd_class)
    out = np.zeros(arr.shape, dtype=np.float64)
    for i, c in enumerate(arr):
        if _as_int(c) in _NLCD_WATER:
            out[i] = 1.0
    return out


def _as_int(value: object) -> int:
    """Coerce a scalar to int; return -1 for anything uncoercible."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1
