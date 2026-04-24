"""Pure-Python computation kernels for the soil saturation hazard model.

All functions operate on numpy arrays and are fully testable without Spark.
Each function maps directly to an equation from the model specification.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# ===========================================================================
# Section 2 — Data Quality + Validation
# ===========================================================================


def validate_precipitation(
    p: NDArray[np.float64],
    p_max: float = 500.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validate daily precipitation: negative → 0, >p_max → capped.

    Args:
        p: Raw precipitation array (mm/day).
        p_max: Maximum plausible daily precipitation (mm).

    Returns:
        Tuple of (cleaned precipitation, coverage flag).
        coverage_flag = True where value is valid.
    """
    result = p.copy().astype(np.float64)
    coverage = ~np.isnan(result)
    result[result < 0] = 0.0
    result = np.where(np.isnan(result), result, np.clip(result, 0.0, p_max))
    return result, coverage


def validate_temperature(
    t: NDArray[np.float64],
    t_min: float = -60.0,
    t_max: float = 60.0,
) -> NDArray[np.float64]:
    """Validate temperature: clip to physical bounds, preserve NaN.

    Args:
        t: Temperature array (°C).
        t_min: Minimum plausible temperature.
        t_max: Maximum plausible temperature.

    Returns:
        Cleaned temperature array.
    """
    result = t.copy().astype(np.float64)
    valid = ~np.isnan(result)
    result[valid] = np.clip(result[valid], t_min, t_max)
    return result


def clip_outliers(
    v: NDArray[np.float64],
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> NDArray[np.float64]:
    """Percentile-clip values to remove outliers.

    Args:
        v: Input array.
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
# Section 3 — Effective Precipitation
# ===========================================================================


def effective_precipitation(
    p: NDArray[np.float64],
    runoff_coeff: NDArray[np.float64],
    infiltration_cap: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute effective precipitation that enters the soil column.

    P_eff(x,t) = min(P × (1 - C_runoff), I_cap)

    The portion of precipitation remaining after surface runoff, capped
    by the infiltration capacity of the soil.

    Args:
        p: Gross precipitation (mm/day).
        runoff_coeff: Runoff coefficient per cell [0, 1].
        infiltration_cap: Infiltration capacity per cell (mm/hr × 24 → mm/day scale).

    Returns:
        Effective precipitation (mm/day), non-negative.
    """
    p_after_runoff = p * (1.0 - runoff_coeff)
    # Convert infiltration capacity from mm/hr to mm/day (assume 24hr availability)
    i_cap_daily = infiltration_cap * 24.0
    p_eff = np.minimum(p_after_runoff, i_cap_daily)
    return np.maximum(p_eff, 0.0)


# ===========================================================================
# Section 4 — Evapotranspiration
# ===========================================================================


def hargreaves_et(
    t_min: NDArray[np.float64],
    t_max: NDArray[np.float64],
    t_mean: NDArray[np.float64],
    ra: NDArray[np.float64],
    coeff: float = 0.0023,
    exponent: float = 0.5,
    offset: float = 17.8,
    et_min: float = 0.0,
    et_max: float = 15.0,
) -> NDArray[np.float64]:
    """Hargreaves-Samani ET estimation.

    ET(x,t) = C × Ra(x,t) × (T_mean + T_off) × (T_max - T_min)^α

    Args:
        t_min: Daily minimum temperature (°C).
        t_max: Daily maximum temperature (°C).
        t_mean: Daily mean temperature (°C).
        ra: Extraterrestrial radiation proxy (W/m² → mm/day conversion implicit).
        coeff: Hargreaves coefficient C.
        exponent: Temperature range exponent α.
        offset: Temperature offset T_off (°C).
        et_min: Minimum ET (mm/day).
        et_max: Maximum ET (mm/day).

    Returns:
        Estimated ET (mm/day).
    """
    t_range = np.maximum(t_max - t_min, 0.0)
    # Convert radiation W/m² to MJ/m²/day (×0.0864) then to mm/day (÷2.45)
    ra_mm = ra * 0.0864 / 2.45
    et = coeff * ra_mm * (t_mean + offset) * np.power(t_range, exponent)
    et = np.where(np.isnan(et), 0.0, et)
    return np.clip(et, et_min, et_max)


# ===========================================================================
# Section 5 — Soil Water Balance
# ===========================================================================


def soil_drainage(
    saturation_ratio: NDArray[np.float64],
    drainage_factor: NDArray[np.float64],
    storage_capacity: NDArray[np.float64],
    exponent: float = 2.5,
    max_rate_frac: float = 0.25,
) -> NDArray[np.float64]:
    """Compute daily drainage from soil column.

    D(x,t) = C_drain(x) × C_store(x) × max_rate × θ(x,t)^β

    Nonlinear drainage: drains faster when wetter (Brooks-Corey style).

    Args:
        saturation_ratio: Current saturation ratio θ [0, 1].
        drainage_factor: Drainage ability factor per cell [0, 1].
        storage_capacity: Total storage capacity (mm).
        exponent: Nonlinear drainage exponent β.
        max_rate_frac: Maximum daily drainage as fraction of storage.

    Returns:
        Drainage amount (mm/day), non-negative.
    """
    theta_clipped = np.clip(saturation_ratio, 0.0, 1.0)
    d = drainage_factor * storage_capacity * max_rate_frac * np.power(theta_clipped, exponent)
    return np.maximum(d, 0.0)


def water_balance_step(
    s_prev: NDArray[np.float64],
    p_eff: NDArray[np.float64],
    et: NDArray[np.float64],
    drainage: NDArray[np.float64],
    storage_capacity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Single timestep soil water balance update.

    S(x,t) = clamp(S(x,t-1) + P_eff(x,t) - ET(x,t) - D(x,t), 0, C_store)

    Args:
        s_prev: Previous soil moisture state (mm).
        p_eff: Effective precipitation (mm).
        et: Evapotranspiration (mm).
        drainage: Drainage (mm).
        storage_capacity: Maximum storage capacity (mm).

    Returns:
        Updated soil moisture (mm), clamped to [0, C_store].
    """
    s_new = s_prev + p_eff - et - drainage
    return np.clip(s_new, 0.0, storage_capacity)


def saturation_ratio(
    soil_moisture: NDArray[np.float64],
    storage_capacity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute saturation ratio θ(x,t) = S(x,t) / C_store(x).

    Args:
        soil_moisture: Current soil moisture (mm).
        storage_capacity: Storage capacity (mm).

    Returns:
        Saturation ratio [0, 1].
    """
    denom = np.where(storage_capacity > 0, storage_capacity, 1.0)
    theta = soil_moisture / denom
    return np.clip(theta, 0.0, 1.0)


def run_water_balance(
    precip_eff: NDArray[np.float64],
    et: NDArray[np.float64],
    storage_capacity: NDArray[np.float64],
    drainage_factor: NDArray[np.float64],
    initial_fraction: float = 0.40,
    drainage_exponent: float = 2.5,
    max_drainage_frac: float = 0.25,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Run full water balance time series for a single cell.

    Iterates daily: balance → drainage → update → saturation ratio.

    Args:
        precip_eff: Effective precipitation time series (mm/day).
        et: ET time series (mm/day).
        storage_capacity: Cell storage capacity scalar (mm), broadcast.
        drainage_factor: Cell drainage factor scalar [0, 1], broadcast.
        initial_fraction: Initial moisture as fraction of capacity.
        drainage_exponent: Nonlinear drainage exponent.
        max_drainage_frac: Max daily drainage fraction.

    Returns:
        Tuple of (soil_moisture, saturation_ratio, drainage) arrays.
    """
    n = len(precip_eff)
    s = np.zeros(n)
    theta = np.zeros(n)
    d = np.zeros(n)

    s_prev = storage_capacity * initial_fraction

    for t in range(n):
        theta_prev = saturation_ratio(
            np.array([s_prev]), np.array([storage_capacity]),
        )[0]

        d[t] = soil_drainage(
            np.array([theta_prev]),
            np.array([drainage_factor]),
            np.array([storage_capacity]),
            exponent=drainage_exponent,
            max_rate_frac=max_drainage_frac,
        )[0]

        s[t] = water_balance_step(
            np.array([s_prev]),
            np.array([precip_eff[t]]),
            np.array([et[t]]),
            np.array([d[t]]),
            np.array([storage_capacity]),
        )[0]

        theta[t] = saturation_ratio(
            np.array([s[t]]), np.array([storage_capacity]),
        )[0]

        s_prev = s[t]

    return s, theta, d


# ===========================================================================
# Section 6 — Lateral Redistribution Adjustment
# ===========================================================================


def lateral_moisture_adjustment(
    theta: NDArray[np.float64],
    lateral_factor: float,
    weight: float = 0.10,
) -> NDArray[np.float64]:
    """Adjust saturation ratio for lateral moisture redistribution.

    θ_adj(x,t) = θ(x,t) + w × L(x) × (1 - θ(x,t))

    Cells in convergent positions (high L) receive additional moisture
    proportional to their remaining capacity.

    Args:
        theta: Saturation ratio time series [0, 1].
        lateral_factor: Lateral redistribution factor for this cell [0, 1].
        weight: Global lateral weight parameter.

    Returns:
        Adjusted saturation ratio [0, 1].
    """
    adjustment = weight * lateral_factor * (1.0 - theta)
    theta_adj = theta + adjustment
    return np.clip(theta_adj, 0.0, 1.0)


# ===========================================================================
# Section 7 — Temporal Operators
# ===========================================================================


def rolling_mean(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling mean over window days.

    Args:
        x: Input time series (1D, per cell).
        window: Window size in time steps.

    Returns:
        Rolling mean array (NaN-padded for incomplete windows).
    """
    n = len(x)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = x[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 0:
            result[i] = np.mean(valid)
    return result


def rolling_max(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling max over window days.

    Args:
        x: Input time series.
        window: Window size.

    Returns:
        Rolling max array.
    """
    n = len(x)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = x[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 0:
            result[i] = np.max(valid)
    return result


def rolling_std(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling standard deviation.

    Args:
        x: Input time series.
        window: Window size.

    Returns:
        Rolling std array.
    """
    n = len(x)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_vals = x[i - window + 1: i + 1]
        valid = window_vals[~np.isnan(window_vals)]
        if len(valid) > 1:
            result[i] = np.std(valid)
        elif len(valid) == 1:
            result[i] = 0.0
    return result


def cumulative_surplus(
    theta: NDArray[np.float64],
    threshold: float,
) -> NDArray[np.float64]:
    """Cumulative moisture surplus above a threshold.

    W_cum(x,t) = Σ max(θ(x,τ) - threshold, 0) for τ ≤ t

    Args:
        theta: Saturation ratio time series.
        threshold: Threshold fraction (e.g., field capacity = 0.65).

    Returns:
        Cumulative surplus array.
    """
    surplus = np.maximum(theta - threshold, 0.0)
    return np.nancumsum(surplus)


def precipitation_persistence(
    precip: NDArray[np.float64],
    threshold_mm: float = 1.0,
    window: int = 7,
) -> NDArray[np.float64]:
    """Count of wet days (P > threshold) in rolling window.

    P_persist(x,t) = Σ 1[P(x,t-i) > threshold] for i in [0, k)

    Args:
        precip: Daily precipitation time series (mm).
        threshold_mm: Minimum rainfall to count as wet day.
        window: Window size in days.

    Returns:
        Rolling wet day count array.
    """
    wet = (precip > threshold_mm).astype(np.float64)
    n = len(wet)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        result[i] = np.sum(wet[i - window + 1: i + 1])
    return result


# ===========================================================================
# Section 8 — Threshold Exceedance
# ===========================================================================


def threshold_exceedance(
    theta: NDArray[np.float64],
    threshold: float,
) -> NDArray[np.bool_]:
    """Compute threshold exceedance indicator.

    I(x,t) = 1[θ(x,t) > threshold]

    Args:
        theta: Saturation ratio time series.
        threshold: Exceedance threshold.

    Returns:
        Boolean indicator array.
    """
    return theta > threshold


def rolling_exceedance_count(
    indicator: NDArray[np.bool_],
    window: int,
) -> NDArray[np.float64]:
    """Rolling count of threshold exceedances.

    E_k(x,t) = Σ I(x,t-i) for i in [0, k)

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
# Section 9 — Climatology
# ===========================================================================


def monthly_climatology(
    theta: NDArray[np.float64],
    months: NDArray[np.int32],
) -> dict[int, float]:
    """Compute monthly mean saturation climatology.

    θ_clim(x,m) = mean(θ(x,t)) for all t where month(t) = m.

    Args:
        theta: Saturation ratio time series.
        months: Month number (1-12) for each timestep.

    Returns:
        Dict mapping month -> mean saturation ratio.
    """
    clim: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(theta)
        if np.any(mask):
            clim[m] = float(np.mean(theta[mask]))
        else:
            clim[m] = 0.0
    return clim


def monthly_climatology_std(
    theta: NDArray[np.float64],
    months: NDArray[np.int32],
) -> dict[int, float]:
    """Compute monthly std of saturation ratio.

    Args:
        theta: Saturation ratio time series.
        months: Month number (1-12) for each timestep.

    Returns:
        Dict mapping month -> std of saturation ratio.
    """
    clim_std: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(theta)
        if np.sum(mask) > 1:
            clim_std[m] = float(np.std(theta[mask]))
        else:
            clim_std[m] = 1.0
    return clim_std


def empirical_percentile_rank(
    theta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute empirical percentile rank for each saturation value.

    Args:
        theta: Saturation ratio array.

    Returns:
        Percentile rank array (0-100).
    """
    result = np.full_like(theta, np.nan)
    valid_mask = ~np.isnan(theta)
    valid = theta[valid_mask]
    if len(valid) == 0:
        return result
    sorted_vals = np.sort(valid)
    ranks = np.searchsorted(sorted_vals, valid, side="right") / len(sorted_vals) * 100.0
    result[valid_mask] = ranks
    return result


# ===========================================================================
# Section 10 — Anomaly
# ===========================================================================


def anomaly(
    theta: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """Compute saturation anomaly Δ(x,t) = θ(x,t) - θ_clim(x,month(t)).

    Args:
        theta: Saturation ratio time series.
        months: Month number for each timestep.
        clim_mean: Monthly climatological means.

    Returns:
        Anomaly array.
    """
    result = np.full_like(theta, np.nan)
    for i in range(len(theta)):
        if not np.isnan(theta[i]):
            m = months[i]
            result[i] = theta[i] - clim_mean.get(m, 0.0)
    return result


def normalized_anomaly(
    a: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_std: dict[int, float],
) -> NDArray[np.float64]:
    """Compute normalized anomaly Δ_norm = Δ / σ_clim.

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
# Section 11 — Normalization
# ===========================================================================


def min_max_normalize(
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Min-max normalization to [0, 1].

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


# ===========================================================================
# Section 12 — Hazard Index
# ===========================================================================


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid σ(z) = 1 / (1 + exp(-z)).

    Args:
        z: Input array.

    Returns:
        Sigmoid output in (0, 1).
    """
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def hazard_index(
    theta_norm: NDArray[np.float64],
    e_norm: NDArray[np.float64],
    delta_norm: NDArray[np.float64],
    l_norm: NDArray[np.float64],
    p_norm: NDArray[np.float64],
    a: float = 0.30,
    b: float = 0.20,
    c: float = 0.15,
    d: float = 0.15,
    e: float = 0.20,
) -> NDArray[np.float64]:
    """Compute composite soil saturation hazard index.

    H(x,t) = σ(a*θ_norm + b*E_norm + c*Δ_norm + d*L_norm + e*P_norm)

    Components:
        θ_norm: Normalized saturation ratio (direct moisture level).
        E_norm: Normalized exceedance count (frequency near saturation).
        Δ_norm: Normalized saturation anomaly (departure from baseline).
        L_norm: Normalized lateral wetness (topographic moisture convergence).
        P_norm: Normalized precipitation persistence (prolonged wet periods).

    Args:
        theta_norm-p_norm: Normalized component arrays.
        a-e: Component weights.

    Returns:
        Hazard index array in (0, 1).
    """
    def safe(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(arr), 0.0, arr)

    z = (
        a * safe(theta_norm)
        + b * safe(e_norm)
        + c * safe(delta_norm)
        + d * safe(l_norm)
        + e * safe(p_norm)
    )
    return sigmoid(z)
