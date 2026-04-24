"""Pure-Python computation kernels for the wind loading hazard model.

All functions operate on numpy arrays and are fully testable without Spark.
Each function maps directly to an equation from the model specification.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# ===========================================================================
# Section 2 — Data Quality + Validation
# ===========================================================================


def validate_wind_speed(
    v: NDArray[np.float64],
    v_max: float = 100.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validate wind speed: negative → NaN, >v_max → flagged as anomaly.

    Args:
        v: Raw wind speed array (m/s).
        v_max: Maximum plausible speed (m/s).

    Returns:
        Tuple of (cleaned speed array, coverage flag array).
        coverage_flag = True where value is valid.
    """
    result = v.copy().astype(np.float64)
    result[result < 0] = np.nan
    anomaly = result > v_max
    coverage = ~np.isnan(result) & ~anomaly
    return result, coverage


def validate_wind_direction(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize wind direction to [0, 360).

    Args:
        theta: Wind direction array (degrees meteorological).

    Returns:
        Normalized direction array, NaN preserved.
    """
    result = theta.copy().astype(np.float64)
    valid = ~np.isnan(result)
    result[valid] = result[valid] % 360.0
    return result


def clip_outliers(
    v: NDArray[np.float64],
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> NDArray[np.float64]:
    """Percentile-clip wind speed to remove outliers.

    Args:
        v: Wind speed array.
        p_low: Lower percentile bound.
        p_high: Upper percentile bound.

    Returns:
        Clipped array.
    """
    valid = v[~np.isnan(v)]
    if len(valid) == 0:
        return v.copy()
    low = np.percentile(valid, p_low)
    high = np.percentile(valid, p_high)
    return np.clip(v, low, high)


# ===========================================================================
# Section 2 — Direction conversion
# ===========================================================================


def direction_to_radians(theta_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert meteorological direction (FROM) to mathematical radians (TO).

    θ_rad = radians(270 - θ_deg), clipped to [0, 2π].

    Args:
        theta_deg: Direction in degrees meteorological (0-360, FROM).

    Returns:
        Direction in radians [0, 2π], TO direction.
    """
    result = np.radians(270.0 - theta_deg)
    result = result % (2 * np.pi)
    return result


# ===========================================================================
# Section 3 — Terrain + Roughness Adjustment
# ===========================================================================


def roughness_factor(
    z0: NDArray[np.float64],
    z_ref: float = 10.0,
    beta: float = 0.15,
    z0_min: float = 0.0001,
    z0_max: float = 2.0,
) -> NDArray[np.float64]:
    """Compute roughness adjustment factor f_r(x).

    f_r(x) = (z_ref / z0(x))^β

    Args:
        z0: Roughness length array (m).
        z_ref: Reference height (m).
        beta: Roughness exponent [0.1, 0.3].
        z0_min: Minimum z0 bound.
        z0_max: Maximum z0 bound.

    Returns:
        Roughness factor array.
    """
    z0_clipped = np.clip(z0, max(z0_min, 1e-6), z0_max)
    return np.power(z_ref / z0_clipped, beta)


def slope_factor(
    slope_rad: NDArray[np.float64],
    gamma: float = 0.5,
    f_s_max: float = 2.0,
) -> NDArray[np.float64]:
    """Compute slope amplification factor f_s(x).

    f_s(x) = 1 + γ * S(x), clipped to [1, f_s_max].

    Args:
        slope_rad: Slope array in radians.
        gamma: Amplification coefficient.
        f_s_max: Maximum slope factor.

    Returns:
        Slope factor array.
    """
    f_s = 1.0 + gamma * slope_rad
    return np.clip(f_s, 1.0, f_s_max)


def exposure_factor(
    f_r: NDArray[np.float64],
    f_s: NDArray[np.float64],
    f_e_min: float = 0.5,
    f_e_max: float = 3.0,
) -> NDArray[np.float64]:
    """Compute combined exposure factor f_e(x) = f_r(x) * f_s(x).

    Args:
        f_r: Roughness factor array.
        f_s: Slope factor array.
        f_e_min: Minimum exposure factor.
        f_e_max: Maximum exposure factor.

    Returns:
        Exposure factor array, clipped to [f_e_min, f_e_max].
    """
    return np.clip(f_r * f_s, f_e_min, f_e_max)


def terrain_adjusted_speed(
    v: NDArray[np.float64],
    f_e: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute terrain-adjusted wind speed V₁(x,t) = V(x,t) * f_e(x).

    Args:
        v: Raw wind speed array (m/s).
        f_e: Exposure factor array (per cell, broadcast to time).

    Returns:
        Terrain-adjusted wind speed array.
    """
    return v * f_e


# ===========================================================================
# Section 4 — Coastal Amplification
# ===========================================================================


def marine_exposure(
    d_coast: NDArray[np.float64],
    lambda_decay: float = 0.1,
) -> NDArray[np.float64]:
    """Compute marine exposure M(x) = exp(-λ * d_coast(x)).

    Args:
        d_coast: Distance to coast in meters.
        lambda_decay: Exponential decay rate (per meter).

    Returns:
        Marine exposure array [0, 1].
    """
    return np.exp(-lambda_decay * d_coast)


def coastal_amplification(
    m_exposure: NDArray[np.float64],
    alpha: float = 0.3,
    f_c_min: float = 1.0,
    f_c_max: float = 1.5,
) -> NDArray[np.float64]:
    """Compute coastal amplification factor f_c(x) = 1 + α * M(x).

    Args:
        m_exposure: Marine exposure array.
        alpha: Amplification coefficient.
        f_c_min: Minimum coastal factor.
        f_c_max: Maximum coastal factor.

    Returns:
        Coastal amplification factor array, clipped to [f_c_min, f_c_max].
    """
    f_c = 1.0 + alpha * m_exposure
    return np.clip(f_c, f_c_min, f_c_max)


def coastal_adjusted_speed(
    v1: NDArray[np.float64],
    f_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute coastal-adjusted wind V₂(x,t) = V₁(x,t) * f_c(x).

    Args:
        v1: Terrain-adjusted wind speed.
        f_c: Coastal amplification factor.

    Returns:
        Coastal-adjusted wind speed.
    """
    return v1 * f_c


# ===========================================================================
# Section 5 — Gust Model
# ===========================================================================


def gust_speed(
    v2: NDArray[np.float64],
    g: NDArray[np.float64],
    g_min: float = 1.1,
    g_max: float = 2.0,
) -> NDArray[np.float64]:
    """Compute peak gust wind speed V_g(x,t) = G(x) * V₂(x,t).

    Args:
        v2: Coastal-adjusted wind speed.
        g: Gust factor array (per cell).
        g_min: Minimum gust factor.
        g_max: Maximum gust factor.

    Returns:
        Peak gust wind speed.
    """
    g_clipped = np.clip(g, g_min, g_max)
    return g_clipped * v2


# ===========================================================================
# Section 6 — Dynamic Pressure
# ===========================================================================


def dynamic_pressure(
    v_g: NDArray[np.float64],
    rho: float = 1.225,
) -> NDArray[np.float64]:
    """Compute dynamic pressure q(x,t) = 0.5 * ρ * V_g(x,t)².

    Args:
        v_g: Peak gust wind speed (m/s).
        rho: Air density (kg/m³).

    Returns:
        Dynamic pressure (Pascals).
    """
    return 0.5 * rho * v_g ** 2


# ===========================================================================
# Section 7 — Vector Decomposition
# ===========================================================================


def vector_components(
    v_g: NDArray[np.float64],
    theta_rad: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Decompose gust speed into u,v components.

    u(x,t) = V_g * cos(θ_rad)
    v(x,t) = V_g * sin(θ_rad)

    Args:
        v_g: Peak gust wind speed.
        theta_rad: Direction in radians (TO direction).

    Returns:
        Tuple of (u, v) component arrays.
    """
    u = v_g * np.cos(theta_rad)
    v = v_g * np.sin(theta_rad)
    return u, v


# ===========================================================================
# Section 8 — Temporal Operators
# ===========================================================================


def rolling_mean(
    q: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling mean of dynamic pressure over window days.

    μ_k(x,t) = (1/k) Σ q(x,t-i) for i in [0, k)

    Args:
        q: Dynamic pressure time series (1D, per cell).
        window: Window size in time steps.

    Returns:
        Rolling mean array (NaN-padded for incomplete windows).
    """
    n = len(q)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = q[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 0:
            result[i] = np.mean(valid)
    return result


def rolling_max(
    q: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling max of dynamic pressure.

    q_max_k(x,t) = max(q(x,t-i)) for i in [0, k)

    Args:
        q: Dynamic pressure time series.
        window: Window size.

    Returns:
        Rolling max array.
    """
    n = len(q)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = q[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 0:
            result[i] = np.max(valid)
    return result


def rolling_variance(
    q: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling variance of dynamic pressure.

    σ²_k(x,t) = (1/k) Σ (q(x,t-i) - μ_k)²

    Args:
        q: Dynamic pressure time series.
        window: Window size.

    Returns:
        Rolling variance array.
    """
    n = len(q)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = q[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 1:
            result[i] = np.var(valid)
        elif len(valid) == 1:
            result[i] = 0.0
    return result


def rolling_std(
    q: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling standard deviation σ_k = sqrt(σ²_k).

    Args:
        q: Dynamic pressure time series.
        window: Window size.

    Returns:
        Rolling std array.
    """
    return np.sqrt(rolling_variance(q, window))


def cumulative_exposure(
    q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Cumulative total exposure W_cum(x,t) = Σ q(x,τ) for τ ≤ t.

    Args:
        q: Dynamic pressure time series.

    Returns:
        Cumulative sum array (NaN-safe).
    """
    result = np.nancumsum(q)
    # Propagate NaN positions
    nan_mask = np.isnan(q)
    result[nan_mask] = np.nan
    return result


def windowed_cumulative(
    q: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Windowed cumulative W_k(x,t) = Σ q(x,t-i) for i in [0, k).

    Args:
        q: Dynamic pressure time series.
        window: Window size.

    Returns:
        Windowed cumulative array.
    """
    n = len(q)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = q[i - window + 1: i + 1]
        result[i] = np.nansum(window_vals)
    return result


# ===========================================================================
# Section 9 — Extreme Events
# ===========================================================================


def extreme_indicator(
    v_g: NDArray[np.float64],
    threshold: float,
) -> NDArray[np.bool_]:
    """Compute extreme event indicator I(x,t) = 1[V_g > threshold].

    Args:
        v_g: Peak gust wind speed.
        threshold: Exceedance threshold (m/s).

    Returns:
        Boolean indicator array.
    """
    return v_g > threshold


def rolling_exceedance_count(
    indicator: NDArray[np.bool_],
    window: int,
) -> NDArray[np.float64]:
    """Rolling count of threshold exceedances E_k(x,t) = Σ I(x,t-i).

    Args:
        indicator: Boolean indicator time series.
        window: Window size.

    Returns:
        Rolling exceedance count array.
    """
    i_float = indicator.astype(np.float64)
    n = len(i_float)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        result[i] = np.sum(i_float[i - window + 1: i + 1])
    return result


# ===========================================================================
# Section 10 — Variability + Persistence
# ===========================================================================


def directional_persistence(
    theta_rad: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Directional persistence P(x,t) = (1/k) Σ cos(θ(t) - θ(t-i)).

    Values near 1 indicate persistent direction, near 0 = variable.

    Args:
        theta_rad: Direction in radians time series.
        window: Window size.

    Returns:
        Directional persistence array in [-1, 1].
    """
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
# Section 12 — Climatology
# ===========================================================================


def monthly_climatology(
    q: NDArray[np.float64],
    months: NDArray[np.int32],
) -> dict[int, float]:
    """Compute monthly mean climatology μ_clim(x,m).

    Args:
        q: Dynamic pressure time series.
        months: Month number (1-12) for each timestep.

    Returns:
        Dict mapping month -> mean pressure.
    """
    clim: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(q)
        if np.any(mask):
            clim[m] = float(np.mean(q[mask]))
        else:
            clim[m] = 0.0
    return clim


def monthly_climatology_std(
    q: NDArray[np.float64],
    months: NDArray[np.int32],
) -> dict[int, float]:
    """Compute monthly std climatology σ_clim(x,m).

    Args:
        q: Dynamic pressure time series.
        months: Month number (1-12) for each timestep.

    Returns:
        Dict mapping month -> std pressure.
    """
    clim_std: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(q)
        if np.sum(mask) > 1:
            clim_std[m] = float(np.std(q[mask]))
        else:
            clim_std[m] = 1.0  # avoid division by zero
    return clim_std


def empirical_percentile_rank(
    q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute empirical percentile rank for each value.

    Args:
        q: Dynamic pressure array.

    Returns:
        Percentile rank array (0-100).
    """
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
# Section 13 — Anomaly
# ===========================================================================


def anomaly(
    q: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """Compute anomaly A(x,t) = q(x,t) - μ_clim(x,month(t)).

    Args:
        q: Dynamic pressure time series.
        months: Month number for each timestep.
        clim_mean: Monthly climatological means.

    Returns:
        Anomaly array.
    """
    result = np.full_like(q, np.nan)
    for i in range(len(q)):
        if not np.isnan(q[i]):
            m = months[i]
            result[i] = q[i] - clim_mean.get(m, 0.0)
    return result


def normalized_anomaly(
    a: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_std: dict[int, float],
) -> NDArray[np.float64]:
    """Compute normalized anomaly A_norm = A / σ_clim.

    Args:
        a: Anomaly array.
        months: Month number for each timestep.
        clim_std: Monthly climatological standard deviations.

    Returns:
        Normalized anomaly array.
    """
    result = np.full_like(a, np.nan)
    for i in range(len(a)):
        if not np.isnan(a[i]):
            m = months[i]
            sigma = clim_std.get(m, 1.0)
            result[i] = a[i] / max(sigma, 1e-6)
    return result


# ===========================================================================
# Section 14 — Normalization
# ===========================================================================


def min_max_normalize(
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Min-max normalization to [0, 1].

    X_norm = (X - X_min) / (X_max - X_min)

    Args:
        x: Input array.

    Returns:
        Normalized array [0, 1].
    """
    valid = x[~np.isnan(x)]
    if len(valid) == 0:
        return np.full_like(x, np.nan)
    x_min = np.min(valid)
    x_max = np.max(valid)
    denom = x_max - x_min
    if denom < 1e-10:
        return np.where(np.isnan(x), np.nan, 0.5)
    return (x - x_min) / denom


def z_score_normalize(
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Z-score normalization Z = (X - μ) / σ.

    Args:
        x: Input array.

    Returns:
        Z-score normalized array.
    """
    valid = x[~np.isnan(x)]
    if len(valid) == 0:
        return np.full_like(x, np.nan)
    mu = np.mean(valid)
    sigma = np.std(valid)
    if sigma < 1e-10:
        return np.where(np.isnan(x), np.nan, 0.0)
    return (x - mu) / sigma


# ===========================================================================
# Section 15 — Fatigue Functional
# ===========================================================================


def fatigue_damage(
    q: NDArray[np.float64],
    kappa: float = 2.0,
) -> NDArray[np.float64]:
    """Cumulative fatigue damage D(x,t) = Σ q(x,τ)^κ for τ ≤ t.

    Args:
        q: Dynamic pressure time series.
        kappa: Fatigue exponent [1.5, 3].

    Returns:
        Cumulative fatigue damage array.
    """
    q_kappa = np.where(np.isnan(q), 0.0, np.power(np.abs(q), kappa))
    return np.cumsum(q_kappa)


# ===========================================================================
# Section 16 — Hazard Index
# ===========================================================================


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid σ(z) = 1 / (1 + exp(-z)).

    Args:
        z: Input array.

    Returns:
        Sigmoid output in (0, 1).
    """
    # Clip to avoid overflow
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
    """Compute composite hazard index.

    H(x,t) = σ(a*q_norm + b*E_norm + c*Var_norm + d*W_norm + e*D_norm)

    Args:
        q_norm: Normalized dynamic pressure.
        e_norm: Normalized exceedance count.
        var_norm: Normalized variability.
        w_norm: Normalized cumulative exposure.
        d_norm: Normalized fatigue damage.
        a-e: Weights for each component.

    Returns:
        Hazard index array in (0, 1).
    """
    components = np.array([q_norm, e_norm, var_norm, w_norm, d_norm])
    weights = np.array([a, b, c, d, e])

    # Mask NaN components per-element and re-weight using only available data
    valid = ~np.isnan(components)
    # Zero out NaN values for summation
    filled = np.where(valid, components, 0.0)
    weight_grid = np.where(valid, weights[:, np.newaxis], 0.0)
    weight_sums = weight_grid.sum(axis=0)

    # Where all components are NaN, return NaN
    all_missing = weight_sums == 0.0
    # Normalize weights so available components sum to original total weight
    total_weight = sum(weights)
    scale = np.where(all_missing, 1.0, total_weight / weight_sums)

    z = (filled * weight_grid).sum(axis=0) * scale
    result = sigmoid(z)
    result[all_missing] = np.nan
    return result
