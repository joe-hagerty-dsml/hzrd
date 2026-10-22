"""Pure-Python computation kernels for the wind loading hazard model.

After the foundation-first refactor (Phase 3a), env-physics primitives
that overlap with Level 1 / Level 2 foundation engines are thin wrappers
around the canonical implementations:

- ``marine_exposure``        -> ``foundation.terrain.kernels.coastal_exposure``
- ``rolling_mean / max``     -> ``foundation.temporal.rolling.rolling_*``
- ``rolling_variance``       -> ``rolling_std``^2 via temporal.rolling
- ``rolling_std``            -> ``foundation.temporal.rolling.rolling_std`` (ddof=0)
- ``windowed_cumulative``    -> ``foundation.temporal.rolling.rolling_sum``
- ``cumulative_exposure``    -> ``foundation.temporal.rolling.rolling_cumulative_exposure``
- ``rolling_exceedance_count`` -> ``foundation.temporal.rolling.rolling_sum`` (over indicator)
- ``fatigue_damage``         -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``

Wind-specific physics — boundary-layer roughness factor, slope/exposure
combiners, dynamic pressure, gust, vector decomposition, climatology of
dynamic pressure, hazard index — stays here.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling
from hazard_platform.foundation.terrain import kernels as _terrain_kernels

# ===========================================================================
# Section 2 — Data Quality + Validation
# ===========================================================================


def validate_wind_speed(
    v: NDArray[np.float64],
    v_max: float = 100.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validate wind speed: negative -> NaN, >v_max -> flagged as anomaly."""
    result = v.copy().astype(np.float64)
    result[result < 0] = np.nan
    anomaly = result > v_max
    coverage = ~np.isnan(result) & ~anomaly
    return result, coverage


def validate_wind_direction(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize wind direction to [0, 360)."""
    result = theta.copy().astype(np.float64)
    valid = ~np.isnan(result)
    result[valid] = result[valid] % 360.0
    return result


def clip_outliers(
    v: NDArray[np.float64], p_low: float = 1.0, p_high: float = 99.0,
    axis: int | None = None,
) -> NDArray[np.float64]:
    """Percentile-clip wind speed to remove outliers.

    ``axis=None`` (the default) clips against the whole array's
    percentiles. ``axis=-1`` clips each series against its own, which is
    what a ``(n_cells, n_days)`` panel needs - pooling the panel would
    let one cell's outliers set another cell's clip bounds.

    Bitwise identical per series either way: percentiles are selections
    plus a linear interpolation between two order statistics, not a
    summation, so they do not depend on reduction order.
    """
    if axis is None:
        valid = v[~np.isnan(v)]
        if len(valid) == 0:
            return v.copy()
        low = np.percentile(valid, p_low)
        high = np.percentile(valid, p_high)
        return np.clip(v, low, high)

    arr = np.asarray(v, dtype=np.float64)
    all_nan = np.isnan(arr).all(axis=axis, keepdims=True)
    low = np.nanpercentile(
        np.where(all_nan, 0.0, arr), p_low, axis=axis, keepdims=True,
    )
    high = np.nanpercentile(
        np.where(all_nan, 0.0, arr), p_high, axis=axis, keepdims=True,
    )
    clipped = np.clip(arr, low, high)
    # An all-NaN series was returned untouched by the series version.
    return np.where(all_nan, arr, clipped)


def direction_to_radians(theta_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert meteorological direction (FROM) to mathematical radians (TO)."""
    result = np.radians(270.0 - theta_deg)
    return result % (2 * np.pi)


# ===========================================================================
# Section 3 — Terrain + Roughness Adjustment (wind-specific physics)
# ===========================================================================
#
# Inputs come from foundation:
#   z0        <- foundation.grid_static_roughness_length.z0_m
#   slope_deg <- foundation.grid_static_terrain_slope.slope_deg
#
# The boundary-layer roughness conversion is wind-specific physics and is
# intentionally NOT in the terrain foundation engine.


def roughness_factor(
    z0: NDArray[np.float64],
    z_ref: float = 10.0,
    z0_reference: float = 0.03,
    blending_height: float = 60.0,
    z0_min: float = 0.0001,
    z0_max: float = 2.0,
) -> NDArray[np.float64]:
    """Roughness correction carrying a wind from ``z0_reference`` to ``z0``.

    THIS IS A RATIO, AND IT EQUALS EXACTLY 1.0 WHERE THE CELL'S ROUGHNESS
    MATCHES THE OBSERVATION'S. The previous form, ``(z_ref / z0) ** beta``,
    had no reference and so was a GAIN rather than a correction: it never
    fell below 1.273 anywhere in the valid ``z0`` range, meaning a dense
    forest AMPLIFIED the wind, and a cell with textbook open-country
    roughness - the exposure surface observations are referenced to - was
    multiplied by 2.390. The product ``f_r * f_s`` reached 11.2 and only the
    ``f_e_max`` clip hid it, so the clip was doing the physics.

    The correction here is the standard two-step roughness conversion used
    by ESDU 82026 and WAsP, and the basis of ASCE 7's exposure categories.
    In a neutral surface layer the log law gives ``V(z) = (u*/k) ln(z/z0)``.
    Two sites do not share ``u*``, so the wind is carried UP to a blending
    height where the flow no longer feels the surface, and back DOWN over
    the new roughness::

        f_r = [ln(z_b/z0_ref) / ln(z/z0_ref)] * [ln(z/z0) / ln(z_b/z0)]

    Both brackets are 1.0-normalised at ``z0 = z0_reference``, so the
    product is exactly 1.0 there - the property the old form lacked.

    Measured over the full ``z0`` range the factor spans 0.619 (forest) to
    1.132 (smooth ice), against ASCE 7 exposure speed ratios of roughly
    0.82 (Exposure B, suburban) to 1.10 (Exposure D, open water). Rougher
    ground now REDUCES the wind, which is the whole point.

    ``z0_reference`` defaults to 0.03 m, open country - the WMO standard
    exposure for a surface anemometer and ASCE 7's Exposure C, which is
    what both the ASOS observations and the gridMET field represent.
    """
    if z_ref <= z0_max:
        raise ValueError(
            f"z_ref={z_ref} must exceed z0_max={z0_max}; otherwise "
            "ln(z_ref/z0) turns negative and the factor changes sign"
        )
    if blending_height <= z_ref:
        raise ValueError(
            f"blending_height={blending_height} must exceed z_ref={z_ref}; "
            "the wind is carried UP to it before coming back down"
        )
    z0_clipped = np.clip(z0, max(z0_min, 1e-6), z0_max)
    up = np.log(blending_height / z0_reference) / np.log(z_ref / z0_reference)
    down = np.log(z_ref / z0_clipped) / np.log(blending_height / z0_clipped)
    return up * down


def topographic_position_weight(
    tpi_m: NDArray[np.float64],
    reference_m: float = 20.0,
) -> NDArray[np.float64]:
    """Where on the hillslope a cell sits, as ``tanh(TPI / reference)``.

    ``+1`` on a prominent ridge or spur, ``-1`` in a deep hollow, ``0`` on
    a uniform slope *at any steepness*. TPI is elevation minus the mean of
    a surrounding neighbourhood, in metres, from
    :func:`foundation.terrain.raster_kernels.topographic_position_index`.

    ``reference_m`` is the prominence at which the weighting saturates.
    20 m is picked from two places that agree: ASCE 7 applies its
    topographic factor only where the hill height H exceeds roughly 4.5 to
    18 m (the threshold depends on exposure category), and measured over
    333 real gauge cells the 95th percentile of ``|tpi_500m|`` is 20.86 m.
    A consequence worth stating plainly - most cells have small TPI, so
    most cells get almost NO speed-up, which is exactly what the standard
    says: Kzt is 1.0 unless the site is on a hill that qualifies.
    """
    if reference_m <= 0:
        raise ValueError("reference_m must be positive")
    return np.tanh(np.asarray(tpi_m, dtype=np.float64) / reference_m)


def slope_factor(
    slope_rad: NDArray[np.float64],
    gamma: float = 0.5,
    f_s_max: float = 2.0,
    position: NDArray[np.float64] | float = 1.0,
    f_s_min: float = 1.0,
) -> NDArray[np.float64]:
    """Topographic speed-up ``f_s = clip(1 + gamma*S*P, f_s_min, f_s_max)``.

    ``S`` is slope in radians, ``P`` the topographic position weight from
    :func:`topographic_position_weight`.

    WHY POSITION IS NOT OPTIONAL. Without ``P`` this amplified on slope
    MAGNITUDE alone, so a valley floor was sped up exactly like a ridge
    crest. Measured over 333 real gauge cells, 50.2 % sit on a ridge
    (TPI > 0) and 49.5 % in a hollow - so the sign was wrong for about half
    the terrain it touched. ASCE 7's topographic factor applies at crests
    and escarpments; a lee slope or a hollow is sheltered, not accelerated.

    ``S * P`` and not ``P`` alone: flat ground gets no speed-up whatever
    its position, which is right - a broad plateau has no local
    acceleration, and the standard's speed-up is driven by the slope the
    flow has to climb.

    ``f_s_min`` admits a modest shelter credit below 1.0. A design code
    would refuse it (ignoring shelter is the conservative error), but this
    model is ranked against observed damage, and asserting that a hollow
    is as windy as a crest throws away real discrimination. The credit is
    deliberately small because shelter is direction- and scale-dependent
    and only the POSITION is modelled here.

    ``position`` defaults to 1.0, reproducing the position-blind
    behaviour exactly; the pipeline warns when it falls back to that.
    """
    f_s = 1.0 + gamma * slope_rad * position
    return np.clip(f_s, f_s_min, f_s_max)


def exposure_factor(
    f_r: NDArray[np.float64],
    f_s: NDArray[np.float64],
    f_e_min: float = 0.5,
    f_e_max: float = 3.0,
) -> NDArray[np.float64]:
    """Combined exposure factor ``f_e = clip(f_r * f_s, f_e_min, f_e_max)``."""
    return np.clip(f_r * f_s, f_e_min, f_e_max)


def terrain_adjusted_speed(
    v: NDArray[np.float64], f_e: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``V1 = V * f_e``."""
    return v * f_e


# ===========================================================================
# Section 4 — Coastal Amplification
# ===========================================================================


def marine_exposure(
    d_coast_km: NDArray[np.float64], lambda_decay: float = 0.1,
) -> NDArray[np.float64]:
    """Marine exposure ``M = exp(-lambda * d_coast)``.

    Thin wrapper around
    :func:`hazard_platform.foundation.terrain.kernels.coastal_exposure`.
    Prefer reading ``coastal_exposure`` directly from the foundation
    table ``foundation.grid_static_coastal_exposure`` when available.
    """
    return _terrain_kernels.coastal_exposure(d_coast_km, lam_per_km=lambda_decay)


def coastal_amplification(
    m_exposure: NDArray[np.float64],
    alpha: float = 0.3,
    f_c_min: float = 1.0,
    f_c_max: float = 1.5,
    onshore: NDArray[np.float64] | float = 1.0,
) -> NDArray[np.float64]:
    """Coastal amplification ``f_c = clip(1 + alpha*M*A, fmin, fmax)``.

    ``M`` is marine exposure, a distance decay. ``A`` is the onshore
    alignment from
    :func:`foundation.terrain.kernels.onshore_alignment` - the fraction of
    the wind arriving off the water.

    WHY THE DIRECTION TERM IS NOT OPTIONAL PHYSICS. Without ``A`` this
    amplified a coastal cell by up to 1.3 whatever the wind was doing, so
    an OFFSHORE gale - air that has crossed tens of kilometres of land to
    reach the coast - was given the same marine fetch bonus as an onshore
    one. The amplification exists because an unobstructed sea fetch has
    no roughness to slow the flow; that is a statement about where the air
    came FROM, and it is simply false for half the wind rose.

    ``A`` SCALES THE BONUS, IT DOES NOT GATE THE WIND. At ``A = 0`` this
    returns 1.0 - no amplification - and never 0. An offshore gale is
    still a gale. Hard-zeroing a wind on a direction test is what
    destroyed the tropical cyclone surge term, which zeroed 36 % of its
    days; the floor here is neutral by construction, so the worst this
    can do to a day is decline to amplify it.

    ``onshore`` defaults to 1.0, which reproduces the direction-blind
    behaviour exactly. That default is the CONSERVATIVE reading - every
    wind treated as onshore - and the pipeline warns when it falls back
    to it on cells where the amplification actually acts, because silently
    assuming the worst case is still assuming.
    """
    f_c = 1.0 + alpha * m_exposure * onshore
    return np.clip(f_c, f_c_min, f_c_max)


def coastal_adjusted_speed(
    v1: NDArray[np.float64], f_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``V2 = V1 * f_c``."""
    return v1 * f_c


# ===========================================================================
# Section 5 — Gust
# ===========================================================================


def gust_speed(
    v2: NDArray[np.float64],
    g: NDArray[np.float64],
    g_min: float = 1.1,
    g_max: float = 2.0,
) -> NDArray[np.float64]:
    """``V_g = clip(g, g_min, g_max) * V2``."""
    g_clipped = np.clip(g, g_min, g_max)
    return g_clipped * v2


# ===========================================================================
# Section 6 — Dynamic pressure
# ===========================================================================


def dynamic_pressure(
    v_g: NDArray[np.float64], rho: float = 1.225,
) -> NDArray[np.float64]:
    """``q = 0.5 * rho * V_g^2`` in Pascals."""
    return 0.5 * rho * v_g ** 2


# ===========================================================================
# Section 7 — Vector decomposition
# ===========================================================================


def vector_components(
    v_g: NDArray[np.float64], theta_rad: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``u = V_g * cos(theta_rad)``, ``v = V_g * sin(theta_rad)``."""
    u = v_g * np.cos(theta_rad)
    v = v_g * np.sin(theta_rad)
    return u, v


# ===========================================================================
# Section 8 — Temporal operators (delegate to foundation.temporal.rolling)
# ===========================================================================


def rolling_mean(q: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(q, window=window)


def rolling_max(q: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(q, window=window)


def rolling_variance(q: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Population variance via :func:`temporal.rolling.rolling_std` squared.

    ``ddof=0`` matches the previous in-package implementation.
    """
    s = _temporal_rolling.rolling_std(q, window=window, ddof=0)
    return s ** 2


def rolling_std(q: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`temporal.rolling.rolling_std` with ``ddof=0``."""
    return _temporal_rolling.rolling_std(q, window=window, ddof=0)


def cumulative_exposure(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cumulative exposure via :func:`temporal.rolling.rolling_cumulative_exposure`.

    NaN positions in ``q`` are propagated as NaN in the result to preserve
    the previous wind-pipeline contract (``temporal.rolling`` treats NaN
    as 0 by default).
    """
    out = _temporal_rolling.rolling_cumulative_exposure(q, exponent=1.0)
    nan_mask = np.isnan(np.asarray(q, dtype=np.float64))
    out = out.copy()
    out[nan_mask] = np.nan
    return out


def windowed_cumulative(q: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around ``temporal.rolling.rolling_sum_partial``.

    The *partial* variant: this total feeds the composite index, and a NaN
    spin-up reads there as zero accumulated pressure.
    """
    return _temporal_rolling.rolling_sum_partial(q, window=window)


# ===========================================================================
# Section 9 — Extreme events
# ===========================================================================


def extreme_indicator(
    v_g: NDArray[np.float64], threshold: float,
) -> NDArray[np.bool_]:
    """``I = V_g > threshold``."""
    return v_g > threshold


def rolling_exceedance_count(
    indicator: NDArray[np.bool_], window: int,
) -> NDArray[np.float64]:
    """Rolling count of True samples, via :func:`temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(
        np.asarray(indicator, dtype=np.float64), window=window,
    )


# ===========================================================================
# Section 10 — Variability + persistence (wind-specific)
# ===========================================================================


def rolling_mean_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean_partial`."""
    return _temporal_rolling.rolling_mean_partial(x, window=window)


def rolling_max_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max_partial`."""
    return _temporal_rolling.rolling_max_partial(x, window=window)


def rolling_std_partial(
    x: NDArray[np.float64], window: int, ddof: int = 1,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_std_partial`."""
    return _temporal_rolling.rolling_std_partial(x, window=window, ddof=ddof)


def rolling_exceedance_count_partial(
    x: NDArray[np.float64], window: int, threshold: float = 0.5,
) -> NDArray[np.float64]:
    """Wrapper around ``foundation.temporal.rolling``'s partial counter.

    The *partial* variant: NaN through spin-up reads as zero exceedances in
    the composite index and steps it when the window fills.
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        x, window=window, threshold=threshold,
    )


def directional_persistence(
    theta_rad: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """``P(t) = (1/k) * sum cos(theta(t) - theta(t-i))`` in ``[-1, 1]``.

    Computed over PARTIAL windows during spin-up: before the window fills,
    the mean is taken over however much record exists rather than left NaN.
    Persistence feeds the composite index, and a NaN there reads as zero
    persistence and steps the index on the day the window fills. The slice
    and the reduction are unchanged once ``t >= window``, so the steady state
    is bit-identical to the trailing-only form.
    """
    n = len(theta_rad)
    result = np.full(n, np.nan)
    for i in range(n):
        current = theta_rad[i]
        if np.isnan(current):
            continue
        window_vals = theta_rad[max(0, i - window + 1): i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 0:
            result[i] = np.mean(np.cos(current - valid))
    return result


# ===========================================================================
# Section 12 — Climatology + anomaly (delegate to foundation.climatology)
# ===========================================================================


def monthly_climatology(
    q: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_dict`."""
    return _climatology_kernels.monthly_climatology_dict(q, months)


def monthly_climatology_std(
    q: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_std_dict`."""
    return _climatology_kernels.monthly_climatology_std_dict(q, months)


def empirical_percentile_rank(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.empirical_percentile_rank_100`."""
    return _climatology_kernels.empirical_percentile_rank_100(q)


# ===========================================================================
# Section 13 — Anomaly (delegate to foundation.climatology)
# ===========================================================================


def anomaly(
    q: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.anomaly_from_dict`."""
    return _climatology_kernels.anomaly_from_dict(q, months, clim_mean)


def normalized_anomaly(
    a: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_std: dict[int, float],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.normalized_anomaly_from_dict`."""
    return _climatology_kernels.normalized_anomaly_from_dict(a, months, clim_std)


# ===========================================================================
# Section 14 — Normalization (kept local; small generic utilities)
# ===========================================================================


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Domain-wide min-max normalization to [0, 1].

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`.
    """
    return _numerics_kernels.min_max_normalize(x)


def z_score_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """``Z = (X - mu) / sigma``."""
    valid = x[~np.isnan(x)]
    if len(valid) == 0:
        return np.full_like(x, np.nan)
    mu = np.mean(valid)
    sigma = np.std(valid)
    if sigma < 1e-10:
        return np.where(np.isnan(x), np.nan, 0.0)
    return (x - mu) / sigma


# ===========================================================================
# Section 15 — Fatigue functional
# ===========================================================================


def fatigue_damage(
    q: NDArray[np.float64], kappa: float = 2.0,
) -> NDArray[np.float64]:
    """``D(t) = sum |q|^kappa`` via :func:`temporal.rolling.rolling_cumulative_exposure`."""
    return _temporal_rolling.rolling_cumulative_exposure(np.abs(q), exponent=kappa)


# ===========================================================================
# Section 16 — Hazard index (wind-specific composite)
# ===========================================================================


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid, clipped to +-500.

    Wrapper around :func:`foundation.numerics.kernels.logistic`. This hazard
    shipped with the simple form, which is NOT bitwise equal to the two-branch
    ``logistic_stable`` the other six use, so the delegation target is not
    interchangeable.
    """
    return _numerics_kernels.logistic(z)


def hazard_index(
    q_norm: NDArray[np.float64],
    e_norm: NDArray[np.float64],
    var_norm: NDArray[np.float64],
    w_norm: NDArray[np.float64],
    d_norm: NDArray[np.float64],
    a: float = 1.00,
    b: float = 0.0,
    c: float = 0.0,
    d: float = 0.0,
    e: float = 0.0,
) -> NDArray[np.float64]:
    """Wind hazard index: sigmoid of a weighted sum, NaN-safe.

    The defaults MIRROR
    :class:`~hazard_platform.hazards.wind.config.HazardIndexConfig`, and
    ``tests/unit/test_wind_cadence.py`` asserts that they still do. They
    used to be the five-term blend 0.30/0.20/0.15/0.20/0.15, which became
    wrong when the four non-pressure terms were dropped - and wrong in the
    quiet way, because the pipeline always passes its config explicitly, so
    only a DIRECT caller would have got the retired model back. A test
    calling this without weights would have been measuring a model that no
    longer ships, and nothing would have said so.
    """
    components = np.array([q_norm, e_norm, var_norm, w_norm, d_norm])
    weights = np.array([a, b, c, d, e])
    valid = ~np.isnan(components)
    filled = np.where(valid, components, 0.0)
    weight_grid = np.where(valid, weights[:, np.newaxis], 0.0)
    weight_sums = weight_grid.sum(axis=0)
    all_missing = weight_sums == 0.0
    total_weight = sum(weights)
    # The divisor is made safe BEFORE dividing, not after. ``np.where``
    # evaluates both branches, so ``total_weight / weight_sums`` runs on
    # the zeros too and emits a divide-by-zero warning for values that are
    # then discarded. That was invisible while all five weights were
    # non-zero - ``weight_sums`` could only reach zero if every term was
    # NaN - and became routine once four weights were dropped to zero,
    # because any row with a missing pressure now sums to zero.
    #
    # Bitwise identical: where ``all_missing`` is False the divisor is
    # unchanged, and where it is True the quotient was already discarded.
    safe_sums = np.where(all_missing, 1.0, weight_sums)
    scale = np.where(all_missing, 1.0, total_weight / safe_sums)
    z = (filled * weight_grid).sum(axis=0) * scale
    single_term = sum(1 for w in weights if w > 0.0) == 1
    result = z if single_term else sigmoid(z)
    result = np.asarray(result, dtype=np.float64).copy()
    result[all_missing] = np.nan
    return result


def directional_persistence_panel(
    theta_rad: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Panel form of :func:`directional_persistence`, row by row.

    Deliberately *not* vectorized across the time axis. Each output is
    ``mean(cos(theta(t) - valid_window_values))``, a reduction over the
    trailing window; computing that as a 2-D axis reduction changes
    NumPy's pairwise summation order and so perturbs the result by ~1
    ULP, which is enough to tip the ``round(x, 4)`` this feeds. Looping
    the rows keeps it bit-exact.

    This kernel is ~17% of the wind pipeline's runtime, so the rest of
    the pipeline still benefits from panelling; see the module docstring
    in :mod:`foundation.temporal.panels`.
    """
    arr = np.atleast_2d(np.asarray(theta_rad, dtype=np.float64))
    out = np.empty(arr.shape, dtype=np.float64)
    for i in range(arr.shape[0]):
        out[i] = directional_persistence(arr[i], window)
    return out


# ---------------------------------------------------------------------------
# Panel wrappers
# ---------------------------------------------------------------------------
#
# The rolling wrappers above already accept ``(n_cells, n_days)`` panels,
# because the foundation kernels they forward to reduce along the last
# axis. The climatology wrappers are dict-keyed and inherently per-cell,
# so they get explicit panel counterparts here.


def monthly_climatology_panel(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_panel`."""
    return _climatology_kernels.monthly_climatology_panel(values, months)


def monthly_climatology_std_panel(
    values: NDArray[np.float64], months: NDArray[np.int32],
    min_obs: int = 2,
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.monthly_climatology_std_panel`.
    """
    return _climatology_kernels.monthly_climatology_std_panel(
        values, months, min_obs=min_obs,
    )


def monthly_climatology_series_panel(
    climatology: NDArray[np.float64], months: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.monthly_climatology_series_panel`.
    """
    return _climatology_kernels.monthly_climatology_series_panel(climatology, months)


def anomaly_panel(
    values: NDArray[np.float64],
    months: NDArray[np.int32],
    climatology: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.anomaly_from_panel`."""
    return _climatology_kernels.anomaly_from_panel(values, months, climatology)


def normalized_anomaly_panel(
    anomaly_values: NDArray[np.float64],
    months: NDArray[np.int32],
    climatology_std: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.normalized_anomaly_from_panel`.
    """
    return _climatology_kernels.normalized_anomaly_from_panel(
        anomaly_values, months, climatology_std,
    )


def empirical_percentile_rank_panel(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around the foundation kernel.

    See :func:`foundation.climatology.kernels.empirical_percentile_rank_100_panel`.
    """
    return _climatology_kernels.empirical_percentile_rank_100_panel(values)
