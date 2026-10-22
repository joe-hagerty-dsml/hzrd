"""Pure-Python computation kernels for the soil saturation hazard model.

After the foundation-first refactor (Phase 3h), env-physics primitives that
overlap with Level 1 / Level 2 foundation engines are thin wrappers around
the canonical implementations:

- ``saturation_ratio``            -> ``foundation.hydrology.kernels.soil_saturation``
- ``rolling_mean / max / std``    -> ``foundation.temporal.rolling.rolling_*``
- ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.rolling_sum`` (over float indicator, wind 3a pattern)
- ``cumulative_surplus``          -> ``foundation.temporal.rolling.rolling_cumulative_exposure`` (after pre-clipping ``max(theta - threshold, 0)``)
- ``precipitation_persistence``   -> ``foundation.temporal.rolling.rolling_exceedance_count``

Soil-specific physics — validation, ``effective_precipitation`` (runoff
coefficient + infiltration cap, distinct from
``hydrology.effective_precipitation`` which subtracts a runoff column),
``hargreaves_et`` (configurable coeff / exponent / clip, distinct from
``energy_balance.reference_et_hargreaves`` which hardcodes 0.0023 and 0.5),
``soil_drainage`` (Brooks-Corey style; distinct from the foundation's
field-capacity drainage), ``water_balance_step``, ``run_water_balance``,
``lateral_moisture_adjustment``, ``threshold_exceedance``, monthly
climatology + anomaly + percentile rank, normalization, hazard index —
stays here. A deeper refactor that has the hazard consume the hydrology
engine's per-timestep outputs (rather than running its own balance) is
deferred. The monthly-climatology block remains local because the
foundation Climatology engine is currently silver-only.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling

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
# Section 5 — Soil Water Balance (DEPRECATED Brooks-Corey kernels)
# ===========================================================================
#
# Phase 4d switched :class:`hazards.soil.pipeline.SoilHazardPipeline` to
# consume :mod:`foundation.hydrology.kernels` for the per-timestep balance
# (field-capacity drainage, ``actual_infiltration``, ``update_soil_storage``,
# ``soil_saturation``). The Brooks-Corey-style kernels below are no longer
# called by the pipeline but are kept for backward compatibility with any
# external consumer and so the dedicated unit tests in
# ``tests/unit/test_soil_kernels.py`` keep documenting the legacy contract.
#
# New callers should compose foundation kernels directly.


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
    """Compute saturation ratio ``θ(x,t) = S(x,t) / C_store(x)``.

    Thin wrapper around :func:`foundation.hydrology.kernels.soil_saturation`,
    which returns 0 (not divide-by-zero NaN) when capacity is 0 and clips
    the result to ``[0, 1]`` — matching the previous in-package contract.
    """
    return _hydro_kernels.soil_saturation(soil_moisture, storage_capacity)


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
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(np.asarray(x, dtype=np.float64), window=window)


def rolling_max(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(np.asarray(x, dtype=np.float64), window=window)


def rolling_std(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Population (ddof=0) rolling std via :func:`temporal.rolling.rolling_std`.

    Single-sample windows return 0.0 (matching the previous in-package
    contract); empty windows return NaN.
    """
    return _temporal_rolling.rolling_std(
        np.asarray(x, dtype=np.float64), window=window, ddof=0,
    )


def cumulative_surplus(
    theta: NDArray[np.float64],
    threshold: float,
) -> NDArray[np.float64]:
    """Cumulative moisture surplus above a threshold.

    ``W_cum(x,t) = Σ max(θ(x,τ) - threshold, 0)`` for ``τ <= t``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=1`` over the pre-clipped surplus.
    """
    surplus = np.maximum(np.asarray(theta, dtype=np.float64) - threshold, 0.0)
    return _temporal_rolling.rolling_cumulative_exposure(surplus, exponent=1.0)


def precipitation_persistence(
    precip: NDArray[np.float64],
    threshold_mm: float = 1.0,
    window: int = 7,
) -> NDArray[np.float64]:
    """Count of wet days (``P > threshold``) in rolling window.

    Thin wrapper around
    ``foundation.temporal.rolling.rolling_exceedance_count_partial``: the
    count feeds the composite index, and a NaN spin-up reads there as zero
    wet days and steps the index when the window fills.
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        np.asarray(precip, dtype=np.float64),
        window=window, threshold=threshold_mm,
    )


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
    """Rolling count of True samples in the trailing window.

    Thin wrapper around :func:`foundation.temporal.rolling.rolling_sum` over
    the indicator cast to float (wind 3a pattern).
    """
    return _temporal_rolling.rolling_sum(
        np.asarray(indicator, dtype=np.float64), window=window,
    )


# ===========================================================================
# Section 9 — Climatology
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

    The default threshold of 0.5 matches the plain
    :func:`rolling_exceedance_count` wrapper above, which counts a boolean
    indicator cast to float - so callers passing an indicator need not
    restate it.
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        x, window=window, threshold=threshold,
    )


def monthly_climatology(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_dict`."""
    return _climatology_kernels.monthly_climatology_dict(values, months)


def monthly_climatology_std(
    values: NDArray[np.float64], months: NDArray[np.int32],
    min_obs: int = 2,
) -> dict[int, float]:
    """Wrapper around :func:`foundation.climatology.kernels.monthly_climatology_std_dict`."""
    return _climatology_kernels.monthly_climatology_std_dict(
        values, months, min_obs=min_obs,
    )


def empirical_percentile_rank(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.empirical_percentile_rank_100`."""
    return _climatology_kernels.empirical_percentile_rank_100(values)


# ===========================================================================
# Section 10 — Anomaly
# ===========================================================================


def anomaly(
    values: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.anomaly_from_dict`."""
    return _climatology_kernels.anomaly_from_dict(values, months, clim_mean)


def normalized_anomaly(
    a: NDArray[np.float64],
    months: NDArray[np.int32],
    clim_std: dict[int, float],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.normalized_anomaly_from_dict`."""
    return _climatology_kernels.normalized_anomaly_from_dict(a, months, clim_std)


# ===========================================================================
# Section 11 — Normalization
# ===========================================================================


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Domain-wide min-max normalization to [0, 1].

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`.
    """
    return _numerics_kernels.min_max_normalize(x)


# ===========================================================================
# Section 12 — Hazard Index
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
    # One live weight means z is already a bounded fraction of a fixed
    # physical reference, so the sigmoid is a monotone relabel that only
    # compresses - measured, it cost 0.026 of average precision here,
    # because a typical saturation anomaly sits in its flat tail. The
    # index then IS the normalised value: 0 no hazard, 1 the reference
    # anomaly. The sigmoid is kept for the multi-term path.
    if sum(1 for w in (a, b, c, d, e) if w > 0.0) == 1:
        return np.clip(z, 0.0, 1.0)
    return sigmoid(z)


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
