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
) -> NDArray[np.float64]:
    """Percentile-clip wind speed to remove outliers."""
    valid = v[~np.isnan(v)]
    if len(valid) == 0:
        return v.copy()
    low = np.percentile(valid, p_low)
    high = np.percentile(valid, p_high)
    return np.clip(v, low, high)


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
# The boundary-layer profile (z_ref / z0)^beta is wind-specific physics
# and is intentionally NOT in the terrain foundation engine.


def roughness_factor(
    z0: NDArray[np.float64],
    z_ref: float = 10.0,
    beta: float = 0.15,
    z0_min: float = 0.0001,
    z0_max: float = 2.0,
) -> NDArray[np.float64]:
    """Boundary-layer roughness factor ``f_r = (z_ref / z0)^beta``."""
    z0_clipped = np.clip(z0, max(z0_min, 1e-6), z0_max)
    return np.power(z_ref / z0_clipped, beta)


def slope_factor(
    slope_rad: NDArray[np.float64],
    gamma: float = 0.5,
    f_s_max: float = 2.0,
) -> NDArray[np.float64]:
    """Slope amplification factor ``f_s = clip(1 + gamma * S, 1, f_s_max)``."""
    f_s = 1.0 + gamma * slope_rad
    return np.clip(f_s, 1.0, f_s_max)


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
) -> NDArray[np.float64]:
    """Wind-specific coastal amplification ``f_c = clip(1 + alpha*M, fmin, fmax)``."""
    f_c = 1.0 + alpha * m_exposure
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
    """Wrapper around :func:`temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(q, window=window)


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


def directional_persistence(
    theta_rad: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """``P(t) = (1/k) * sum cos(theta(t) - theta(t-i))`` in ``[-1, 1]``."""
    n = len(theta_rad)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        current = theta_rad[i]
        if np.isnan(current):
            continue
        window_vals = theta_rad[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 0:
            result[i] = np.mean(np.cos(current - valid))
    return result


# ===========================================================================
# Section 12 — Climatology of dynamic pressure (wind-specific)
# ===========================================================================
#
# TODO (Phase 3 follow-up): when the foundation Climatology engine is
# extended to accept arbitrary derived series (not just silver
# observations), this block can delegate to it and be removed.


def monthly_climatology(
    q: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Per-month mean of dynamic pressure."""
    clim: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(q)
        clim[m] = float(np.mean(q[mask])) if np.any(mask) else 0.0
    return clim


def monthly_climatology_std(
    q: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Per-month std of dynamic pressure (returns 1.0 when undersampled)."""
    clim_std: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(q)
        clim_std[m] = float(np.std(q[mask])) if np.sum(mask) > 1 else 1.0
    return clim_std


def empirical_percentile_rank(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Empirical percentile rank in ``[0, 100]``."""
    result = np.full_like(q, np.nan)
    valid_mask = ~np.isnan(q)
    valid = q[valid_mask]
    if len(valid) == 0:
        return result
    sorted_vals = np.sort(valid)
    ranks = np.searchsorted(sorted_vals, valid, side="right") / len(sorted_vals) * 100.0
    result[valid_mask] = ranks
    return result


# ===========================================================================
# Section 13 — Anomaly (wind-specific climatology)
# ===========================================================================


def anomaly(
    q: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """``A = q - clim_mean[month(t)]``."""
    result = np.full_like(q, np.nan)
    for i in range(len(q)):
        if not np.isnan(q[i]):
            result[i] = q[i] - clim_mean.get(months[i], 0.0)
    return result


def normalized_anomaly(
    a: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_std: dict[int, float],
) -> NDArray[np.float64]:
    """``A_norm = A / clim_std[month(t)]``."""
    result = np.full_like(a, np.nan)
    for i in range(len(a)):
        if not np.isnan(a[i]):
            sigma = clim_std.get(months[i], 1.0)
            result[i] = a[i] / max(sigma, 1e-6)
    return result


# ===========================================================================
# Section 14 — Normalization (kept local; small generic utilities)
# ===========================================================================


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """``X_norm = (X - X_min) / (X_max - X_min)``."""
    valid = x[~np.isnan(x)]
    if len(valid) == 0:
        return np.full_like(x, np.nan)
    x_min = np.min(valid)
    x_max = np.max(valid)
    denom = x_max - x_min
    if denom < 1e-10:
        return np.where(np.isnan(x), np.nan, 0.5)
    return (x - x_min) / denom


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
    """Logistic sigmoid (clipped to avoid overflow)."""
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def hazard_index(
    q_norm: NDArray[np.float64],
    e_norm: NDArray[np.float64],
    var_norm: NDArray[np.float64],
    w_norm: NDArray[np.float64],
    d_norm: NDArray[np.float64],
    a: float = 0.30,
    b: float = 0.20,
    c: float = 0.15,
    d: float = 0.20,
    e: float = 0.15,
) -> NDArray[np.float64]:
    """Wind composite hazard index (sigmoid of weighted sum, NaN-safe)."""
    components = np.array([q_norm, e_norm, var_norm, w_norm, d_norm])
    weights = np.array([a, b, c, d, e])
    valid = ~np.isnan(components)
    filled = np.where(valid, components, 0.0)
    weight_grid = np.where(valid, weights[:, np.newaxis], 0.0)
    weight_sums = weight_grid.sum(axis=0)
    all_missing = weight_sums == 0.0
    total_weight = sum(weights)
    scale = np.where(all_missing, 1.0, total_weight / weight_sums)
    z = (filled * weight_grid).sum(axis=0) * scale
    result = sigmoid(z)
    result[all_missing] = np.nan
    return result
