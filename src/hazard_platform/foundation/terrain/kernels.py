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


def upwind_open_water_fraction(
    distance_to_coast_km: np.ndarray,
    within_cell_water_fraction: np.ndarray | None = None,
) -> np.ndarray:
    """Open water UPWIND of a cell, for an aerosol source term.

    THIS IS NOT THE SAME QUANTITY AS
    :func:`open_water_fraction_from_nlcd`, and conflating the two
    silenced the salt-spray model across most of a coastal state.

    ``source_strength`` multiplies by open water as a NECESSARY factor,
    documented as "there has to be water upwind to generate it", and it
    is evaluated AT THE COAST: the inland attenuation is a separate
    ``exp(-d / L)`` in ``airborne_concentration``, so the source term
    must not carry any distance dependence of its own. What was being
    supplied instead was the WITHIN-CELL water fraction from NLCD class
    11 - how much of the hexagon is pond - which is 0.0 for 73.3 % of 60
    real Rhode Island cells, including one 1.67 km from the coast with
    80 km of fetch. Those cells generated no sea salt at all, and every
    downstream column was exactly zero: airborne concentration, all
    three deposition fluxes, surface load, ESDD, every chloride,
    flashover risk.

    The within-cell fraction is a legitimate quantity - a cell that IS
    water generates over itself, with no transport loss - but it is a
    LOCAL FLOOR, never a veto on the remote marine source.

    So the necessary factor comes from the measured ocean distance
    instead. ``sources.coastline`` is ocean-only by construction (the
    Great Lakes live in a separate Natural Earth layer precisely so that
    fresh water cannot invent a marine chloride source inland), which
    makes a finite distance exactly the evidence wanted: there is a sea
    upwind. HOW FAR it is belongs to the transport term, and a cell deep
    in the continental interior is already handled there - at 1500 km
    against a ~95 km decay length ``exp(-d / L)`` is 1e-7 - so no
    cutoff distance is introduced here and no new constant with it.

    Args:
        distance_to_coast_km: Measured ocean distance. NaN where no
            coastline reader reached the cell.
        within_cell_water_fraction: Optional NLCD class-11 share of the
            cell itself, used as a floor.

    Returns:
        Upwind open-water fraction in ``[0, 1]``.
    """
    d = np.asarray(distance_to_coast_km, dtype=np.float64)
    out = np.where(np.isfinite(d), 1.0, 0.0)
    if within_cell_water_fraction is not None:
        local = np.clip(
            np.nan_to_num(
                np.asarray(within_cell_water_fraction, dtype=np.float64),
                nan=0.0,
            ),
            0.0, 1.0,
        )
        out = np.maximum(out, local)
    return np.clip(out, 0.0, 1.0)


def open_water_fraction_from_nlcd(nlcd_class: np.ndarray) -> np.ndarray:
    """Cell open-water fraction (1.0 for NLCD 11, else 0.0).

    THE CELL'S OWN water, not the water upwind of it - see
    :func:`upwind_open_water_fraction`, which exists because a source
    term was reading this one.
    """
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
