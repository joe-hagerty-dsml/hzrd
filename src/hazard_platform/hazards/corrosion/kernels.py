"""Pure-Python computation kernels for the atmospheric corrosion hazard model.

After the foundation-first refactor (Phase 3e), env-physics primitives that
overlap with Level 1 / Level 2 foundation engines are thin wrappers around
the canonical implementations:

- ``rolling_sum``                       -> ``foundation.temporal.rolling.rolling_sum``
- ``rolling_mean``                      -> ``foundation.temporal.rolling.rolling_mean``
- ``cumulative_exposure``               -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=1)``
- ``rolling_cumulative_exposure``       -> ``foundation.temporal.rolling.rolling_sum`` (windowed; this name pre-dates the unambiguous foundation API)
- ``chronic_corrosion_functional``      -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``
- ``wet_dry_cycle_count``               -> ``foundation.moisture.kernels.wet_dry_cycle_count``

Corrosion-specific physics — validation, the daily TOW model
(``time_of_wetness_daily`` is a corrosion-specific RH+P+T continuous
fraction, distinct from foundation's binary wetness primitive), chloride /
sulfur loading, marine enhancement, temperature factor, multiplicative
baseline favorability, cell-local monthly climatology + anomaly +
percentile rank, normalization, hazard index — stays here. The
``wetness_indicator`` adds a temperature gate on top of the foundation
binary OR so it remains local. The monthly-climatology block remains local
because the foundation Climatology engine is currently silver-only.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.moisture import kernels as _moisture_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling

# ===========================================================================
# Section 2 — Data Quality + Validation
# ===========================================================================


def validate_deposition(
    d: NDArray[np.float64],
    d_max: float = 500.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validate deposition: negative -> 0, >d_max -> capped.

    Args:
        d: Raw deposition array (mg/m2/day).
        d_max: Maximum plausible daily deposition.

    Returns:
        Tuple of (cleaned deposition, coverage flag).
    """
    result = d.copy().astype(np.float64)
    coverage = ~np.isnan(result)
    result[result < 0] = 0.0
    result = np.where(np.isnan(result), result, np.clip(result, 0.0, d_max))
    return result, coverage


def validate_humidity(
    rh: NDArray[np.float64],
    rh_min: float = 0.0,
    rh_max: float = 100.0,
) -> NDArray[np.float64]:
    """Validate humidity: clip to [0, 100], preserve NaN.

    Args:
        rh: Relative humidity array (%).
        rh_min: Minimum valid humidity.
        rh_max: Maximum valid humidity.

    Returns:
        Cleaned humidity array.
    """
    result = rh.copy().astype(np.float64)
    valid = ~np.isnan(result)
    result[valid] = np.clip(result[valid], rh_min, rh_max)
    return result


def validate_temperature(
    t: NDArray[np.float64],
    t_min: float = -60.0,
    t_max: float = 60.0,
) -> NDArray[np.float64]:
    """Validate temperature: clip to physical bounds, preserve NaN.

    Args:
        t: Temperature array (C).
        t_min: Minimum plausible temperature.
        t_max: Maximum plausible temperature.

    Returns:
        Cleaned temperature array.
    """
    result = t.copy().astype(np.float64)
    valid = ~np.isnan(result)
    result[valid] = np.clip(result[valid], t_min, t_max)
    return result


def validate_precipitation(
    p: NDArray[np.float64],
    p_max: float = 500.0,
) -> NDArray[np.float64]:
    """Validate precipitation: negative -> 0, >p_max -> capped.

    Args:
        p: Precipitation array (mm/day).
        p_max: Maximum plausible daily precipitation.

    Returns:
        Cleaned precipitation array.
    """
    result = p.copy().astype(np.float64)
    result[result < 0] = 0.0
    result = np.where(np.isnan(result), result, np.clip(result, 0.0, p_max))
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
# Section 3 — Time-of-Wetness
# ===========================================================================


def wetness_indicator(
    rh: NDArray[np.float64],
    precip: NDArray[np.float64],
    temp: NDArray[np.float64],
    rh_wet: float = 80.0,
    precip_wet: float = 0.5,
) -> NDArray[np.bool_]:
    """Compute binary wetness indicator W(x,t).

    W(x,t) = 1 if RH >= rh_wet OR P > precip_wet, else 0.
    Temperature gating: frozen conditions (T < 0) are not wet.

    Args:
        rh: Relative humidity (%).
        precip: Precipitation (mm).
        temp: Temperature (C).
        rh_wet: Humidity wet threshold (%).
        precip_wet: Precipitation wet threshold (mm).

    Returns:
        Boolean wetness indicator.
    """
    wet = (rh >= rh_wet) | (precip > precip_wet)
    # Temperature gate: no liquid wetness below freezing
    frozen = temp < 0.0
    return wet & ~frozen


def time_of_wetness_daily(
    rh_mean: NDArray[np.float64],
    rh_max: NDArray[np.float64],
    precip: NDArray[np.float64],
    temp: NDArray[np.float64],
    rh_wet: float = 80.0,
    rh_dry: float = 60.0,
    precip_wet: float = 0.5,
    frozen_penalty: float = 0.5,
    hum_weight: float = 0.60,
    dew_boost: float = 0.15,
    max_precip_contrib: float = 0.30,
) -> NDArray[np.float64]:
    """Compute daily time-of-wetness fraction TOW(x,t).

    TOW is a continuous [0,1] estimate of the fraction of the day the
    surface is wet enough for electrochemical corrosion.

    TOW = (w_hum * hum_score + dew_boost_score + precip_score) * temp_penalty

    Args:
        rh_mean: Mean daily relative humidity (%).
        rh_max: Max daily relative humidity (%).
        precip: Daily precipitation (mm).
        temp: Mean daily temperature (C).
        rh_wet: Wet threshold (%).
        rh_dry: Dry threshold (%).
        precip_wet: Precipitation threshold (mm).
        frozen_penalty: Penalty factor for frozen conditions.
        hum_weight: Weight for humidity score.
        dew_boost: Boost when max humidity exceeds wet threshold.
        max_precip_contrib: Maximum precipitation contribution.

    Returns:
        TOW fraction [0, 1].
    """
    # Humidity score
    hum_score = np.clip(
        (rh_mean - rh_dry) / (rh_wet - rh_dry + 1e-10), 0.0, 1.0,
    )

    # Dew/fog boost
    dew = np.where(rh_max >= rh_wet, dew_boost, 0.0)

    # Precipitation score
    precip_score = np.where(
        precip >= precip_wet,
        np.clip(precip / 10.0, 0.0, max_precip_contrib),
        0.0,
    )

    # Temperature penalty
    temp_penalty = np.where(temp < 0, frozen_penalty, 1.0)

    tow = (hum_weight * hum_score + dew + precip_score) * temp_penalty
    return np.clip(tow, 0.0, 1.0)


def tow_rolling(
    tow: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling sum TOW over window days.

    TOW_k(x,t) = sum(TOW(x,t-i)) for i in [0, k)

    Args:
        tow: Daily TOW fraction time series.
        window: Window size in days.

    Returns:
        Rolling TOW sum (wet days equivalent).
    """
    return rolling_sum(tow, window)


def tow_rolling_norm(
    tow: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling normalized TOW.

    TOW_norm(x,t) = TOW_k(x,t) / k

    Args:
        tow: Daily TOW fraction time series.
        window: Window size in days.

    Counted over PARTIAL windows during spin-up, so the first month of a
    record reads as the wet fraction of however much history exists rather
    than NaN. See
    :func:`foundation.temporal.rolling.rolling_mean_partial`.

    Returns:
        Rolling normalized TOW [0, 1].
    """
    return _temporal_rolling.rolling_mean_partial(tow, window=window)


# ===========================================================================
# Section 4 — Chloride Loading
# ===========================================================================


def chloride_loading(
    cl_dry: NDArray[np.float64],
    cl_wet: NDArray[np.float64],
    cl_total: NDArray[np.float64],
    cl_conc: NDArray[np.float64],
    w_dry: float = 0.35,
    w_wet: float = 0.30,
    w_total: float = 0.10,
    w_conc: float = 0.25,
) -> NDArray[np.float64]:
    """Compute chloride loading index.

    Cl_load(x,t) = a1*Cl_dry + a2*Cl_wet + a3*Cl_total + a4*Cl_conc

    All inputs are used as-is (unnormalized) for physics interpretability.
    Normalization occurs at hazard-index level.

    Args:
        cl_dry: Chloride dry deposition (mg/m2/day).
        cl_wet: Chloride wet deposition (mg/m2/day).
        cl_total: Chloride total deposition (mg/m2/day).
        cl_conc: Chloride concentration (mg/L).
        w_dry-w_conc: Component weights.

    Returns:
        Chloride loading index (non-negative).
    """
    cl = (
        w_dry * np.nan_to_num(cl_dry, nan=0.0)
        + w_wet * np.nan_to_num(cl_wet, nan=0.0)
        + w_total * np.nan_to_num(cl_total, nan=0.0)
        + w_conc * np.nan_to_num(cl_conc, nan=0.0)
    )
    return np.maximum(cl, 0.0)


# ===========================================================================
# Section 5 — Sulfur Loading
# ===========================================================================


def sulfur_loading(
    s_dry: NDArray[np.float64],
    sn_wet: NDArray[np.float64],
    w_dry: float = 0.60,
    w_wet: float = 0.40,
) -> NDArray[np.float64]:
    """Compute sulfur loading index.

    S_load(x,t) = b1*S_dry + b2*SN_wet

    Args:
        s_dry: SO2 dry deposition (mg/m2/day).
        sn_wet: S/N wet deposition (mg/m2/day).
        w_dry: Dry deposition weight.
        w_wet: Wet deposition weight.

    Returns:
        Sulfur loading index (non-negative).
    """
    s = (
        w_dry * np.nan_to_num(s_dry, nan=0.0)
        + w_wet * np.nan_to_num(sn_wet, nan=0.0)
    )
    return np.maximum(s, 0.0)


# ===========================================================================
# Section 6 — Marine Enhancement
# ===========================================================================


def marine_enhanced_chloride(
    cl_load: NDArray[np.float64],
    marine_exposure: float,
    alpha: float = 0.50,
) -> NDArray[np.float64]:
    """Apply marine exposure enhancement to chloride loading.

    Cl_marine(x,t) = Cl_load(x,t) * (1 + alpha * M(x))

    Args:
        cl_load: Chloride loading time series.
        marine_exposure: Marine exposure index for this cell [0, 1].
        alpha: Marine amplification coefficient.

    Returns:
        Marine-enhanced chloride loading (non-negative).
    """
    amplification = 1.0 + alpha * marine_exposure
    return np.maximum(cl_load * amplification, 0.0)


# ===========================================================================
# Section 7 — Wet-Dry Cycling
# ===========================================================================


def wet_dry_transitions(
    wetness_ind: NDArray[np.bool_],
) -> NDArray[np.int32]:
    """Count cumulative wet-dry transitions.

    A transition occurs when W(t) != W(t-1).

    Args:
        wetness_ind: Boolean wetness indicator time series.

    Returns:
        Cumulative transition count array.
    """
    n = len(wetness_ind)
    transitions = np.zeros(n, dtype=np.int32)
    w_int = wetness_ind.astype(np.int32)
    for i in range(1, n):
        transitions[i] = transitions[i - 1] + abs(w_int[i] - w_int[i - 1])
    return transitions


def wet_dry_cycle_count(
    wetness_ind: NDArray[np.bool_],
    window: int = 30,
) -> NDArray[np.float64]:
    """Rolling wet-dry cycle count over a window.

    WD_k(x,t) = transitions in [t-k+1, t]

    Thin wrapper around
    :func:`foundation.moisture.kernels.wet_dry_cycle_count_partial`, which
    counts transition pairs ``(W[t], W[t-1])`` and rolling-sums them over
    PARTIAL windows during spin-up. Returns float (foundation contract).

    The *partial* variant is required rather than preferred: this count
    feeds the composite index through ``HazardIndexConfig.c4_wet_dry``, and
    a plain trailing count is NaN for its first 29 samples. The composite
    reads that as zero cycles, so the index steps up on the day the window
    fills - an artifact of how much record precedes a day rather than of
    its weather.
    """
    if window < 2:
        # Preserve the legacy "single-day window" contract: no transitions
        # detectable, return zeros (the moisture kernel rejects window < 2).
        return np.zeros(len(wetness_ind), dtype=np.float64)
    return _moisture_kernels.wet_dry_cycle_count_partial(
        np.asarray(wetness_ind, dtype=np.float64), window=window,
    )


# ===========================================================================
# Section 8 — Temperature Modulation
# ===========================================================================


def temperature_factor(
    temp: NDArray[np.float64],
    gamma: float = 0.03,
    t_ref: float = 25.0,
    t_floor: float = -10.0,
    t_ceiling: float = 45.0,
) -> NDArray[np.float64]:
    """Compute temperature favorability factor.

    f_T(x,t) = exp(gamma * (T_clipped - t_ref))

    Higher temperature generally accelerates corrosion kinetics.
    Bounded to a physically reasonable range.

    Args:
        temp: Temperature array (C).
        gamma: Temperature sensitivity coefficient.
        t_ref: Reference temperature (C).
        t_floor: Minimum temperature for computation.
        t_ceiling: Maximum temperature for computation.

    Returns:
        Temperature factor array (bounded positive).
    """
    t_clipped = np.clip(temp, t_floor, t_ceiling)
    f_t = np.exp(gamma * (t_clipped - t_ref))
    # Normalize so that f_T(t_ref) = 1.0
    return np.clip(f_t, 0.0, 5.0)


# ===========================================================================
# Section 9 — Corrosion Baseline Favorability
# ===========================================================================


def corrosion_baseline(
    tow: NDArray[np.float64],
    cl_marine: NDArray[np.float64],
    s_load: NDArray[np.float64],
    f_temp: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute corrosion baseline favorability.

    C_base(x,t) = TOW(x,t) * norm(Cl_marine) * (1 + 0.3*norm(S_load)) * f_T(x,t)

    Multiplicative form: corrosion requires wetness AND chemical loading
    AND favorable temperature simultaneously.

    Args:
        tow: Time-of-wetness fraction [0, 1].
        cl_marine: Marine-enhanced chloride loading.
        s_load: Sulfur loading.
        f_temp: Temperature factor.

    Returns:
        Corrosion baseline favorability (non-negative).
    """
    # Normalize chloride and sulfur to [0, 1] for multiplicative combination
    cl_n = _safe_normalize(cl_marine)
    s_n = _safe_normalize(s_load)

    c_base = tow * cl_n * (1.0 + 0.3 * s_n) * f_temp
    return np.maximum(c_base, 0.0)


def _safe_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Min-max normalize along the time (last) axis, handling edge cases.

    A 1-D series normalizes over itself, exactly as before. A 2-D
    ``(n_cells, n_days)`` panel normalizes **each cell against its own
    range** - this kernel is called from inside
    :func:`corrosion_baseline`, so pooling the panel would let one
    cell's chloride extremes move another cell's baseline.

    Edge cases match the original per row: an all-NaN row returns all
    zeros, a constant row returns 0.5 where valid and NaN where not.
    Bitwise identical to the series version, since min/max are exact
    selections and the subtract/divide/clip that follow are single IEEE
    operations.
    """
    arr = np.asarray(x, dtype=np.float64)
    nan_mask = np.isnan(arr)
    # min/max over infinities rather than nanmin/nanmax, which warn on
    # all-NaN slices.
    x_min = np.where(nan_mask, np.inf, arr).min(axis=-1, keepdims=True)
    x_max = np.where(nan_mask, -np.inf, arr).max(axis=-1, keepdims=True)
    denom = x_max - x_min
    degenerate = denom < 1e-10
    scaled = np.clip((arr - x_min) / np.where(degenerate, 1.0, denom), 0.0, 1.0)
    out = np.where(degenerate, np.where(nan_mask, np.nan, 0.5), scaled)
    all_nan = nan_mask.all(axis=-1, keepdims=True)
    return np.where(all_nan, 0.0, out)


# ===========================================================================
# Section 10 — Cumulative Corrosive Exposure
# ===========================================================================


def cumulative_exposure(
    c_base: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute open-ended cumulative corrosive exposure.

    ``C_cum(x,t) = sum(C_base(x,tau))`` for ``tau <= t``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=1`` (NaN-as-0 cumsum, matches the previous
    ``np.nancumsum`` contract).
    """
    return _temporal_rolling.rolling_cumulative_exposure(
        np.asarray(c_base, dtype=np.float64), exponent=1.0,
    )


def rolling_cumulative_exposure(
    c_base: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Rolling cumulative corrosive exposure over a window.

    Despite the name, this is a windowed sum (not the open-ended fatigue
    cumulative). Delegates to
    :func:`foundation.temporal.rolling.rolling_sum_partial`.

    The *partial* variant is required rather than preferred: the 30-day
    form feeds the composite index through ``HazardIndexConfig.c5_cumulative``,
    and a plain trailing window is NaN for its first 29 samples. The
    composite reads that as zero exposure, so the index steps up on the day
    the window fills - an artifact of how much record precedes a day rather
    than of its weather.
    """
    return _temporal_rolling.rolling_sum_partial(c_base, window=window)


# ===========================================================================
# Section 11 — Climatology and Anomaly
# ===========================================================================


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


def empirical_percentile_rank(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.empirical_percentile_rank_100`."""
    return _climatology_kernels.empirical_percentile_rank_100(values)


# ===========================================================================
# Section 12 — Spatial Smoothing (placeholder — applied in pipeline)
# ===========================================================================


def neighbor_smooth(
    values: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Placeholder for spatial smoothing (applied per-timestep across cells).

    For single-cell processing this is identity.
    Full spatial smoothing requires neighbor topology.

    Args:
        values: Values to smooth.
        weights: Optional neighbor weights.

    Returns:
        Smoothed values (identity if no weights).
    """
    if weights is None:
        return values.copy()
    return values * weights


# ===========================================================================
# Section 13 — Chronic Corrosion Functional
# ===========================================================================


def chronic_corrosion_functional(
    c_base: NDArray[np.float64],
    kappa: float = 1.5,
) -> NDArray[np.float64]:
    """Compute chronic corrosion accumulation functional.

    ``D_corr(x,t) = sum(C_base(x,tau)^kappa)`` for ``tau <= t``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative inputs are pre-clipped to 0 so the
    fractional exponent stays real-valued (matches the previous
    ``np.maximum(c_base, 0.0)`` contract).
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(c_base, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ===========================================================================
# Section 14 — Hazard Index
# ===========================================================================


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid sigma(z) = 1 / (1 + exp(-z)).

    Args:
        z: Input array.

    Returns:
        Sigmoid output in (0, 1).
    """
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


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


def corrosion_hazard_index(
    tow_norm: NDArray[np.float64],
    cl_norm: NDArray[np.float64],
    s_norm: NDArray[np.float64],
    wd_norm: NDArray[np.float64],
    cum_norm: NDArray[np.float64],
    chronic_norm: NDArray[np.float64],
    anom_norm: NDArray[np.float64],
    c1: float = 0.25,
    c2: float = 0.20,
    c3: float = 0.10,
    c4: float = 0.10,
    c5: float = 0.15,
    c6: float = 0.10,
    c7: float = 0.10,
    scale: float = 6.0,
    center: float = 0.5,
) -> NDArray[np.float64]:
    """Compute composite atmospheric corrosion hazard index.

    H(x,t) = sigma(scale * (z - center))

    where z = c1*TOW + c2*Cl + c3*S + c4*WD + c5*C_cum + c6*D_corr + c7*C_anom

    Args:
        tow_norm-anom_norm: Normalized component arrays [0, 1].
        c1-c7: Component weights.
        scale: Sigmoid scale parameter.
        center: Sigmoid center parameter.

    Returns:
        Hazard index array in (0, 1).
    """
    def safe(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(arr), 0.0, arr)

    z = (
        c1 * safe(tow_norm)
        + c2 * safe(cl_norm)
        + c3 * safe(s_norm)
        + c4 * safe(wd_norm)
        + c5 * safe(cum_norm)
        + c6 * safe(chronic_norm)
        + c7 * safe(anom_norm)
    )
    return sigmoid(scale * (z - center))


# ===========================================================================
# Shared Temporal Utilities
# ===========================================================================


def rolling_sum(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(
        np.asarray(x, dtype=np.float64), window=window,
    )


def rolling_mean(
    x: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(
        np.asarray(x, dtype=np.float64), window=window,
    )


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
