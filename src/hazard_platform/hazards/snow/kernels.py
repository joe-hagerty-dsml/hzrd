"""Pure-Python computation kernels for the snow accretion hazard model.

After the foundation-first refactor (Phase 3g), env-physics primitives that
overlap with Level 1 / Level 2 foundation engines are thin wrappers around
the canonical implementations:

- ``wet_snow_temp_band``          -> Gaussian via ``foundation.phase.kernels.near_freezing_support`` (shifted by t_wet)
- ``snow_density_factor``         -> Gaussian via ``foundation.phase.kernels.near_freezing_support`` (shifted by t_ref) * RH
- ``rolling_sum / mean / max``    -> ``foundation.temporal.rolling.rolling_*``
- ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.rolling_exceedance_count``
- ``chronic_snow_functional``     -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``

Snow-specific physics — validation, ``snow_phase_fraction`` (linear T ramp
distinct from the foundation sigmoid), ``liquid_equivalent`` (snow_water_ratio
decomposition distinct from foundation's P * f_liq form),
``wet_snow_precipitation``, ``sticking_efficiency``, ``wetness_retention``,
``snow_baseline``, monthly climatology + anomaly + percentile rank,
normalization, hazard index — stays here. The monthly-climatology block
remains local because the foundation Climatology engine is currently
silver-only.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.phase import kernels as _phase_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling

# ===========================================================================
# Section 2 -- Validation
# ===========================================================================


def validate_temperature(
    t: NDArray[np.float64], t_min: float = -60.0, t_max: float = 60.0,
) -> NDArray[np.float64]:
    """Clip temperature to physical bounds, preserve NaN."""
    result = t.copy().astype(np.float64)
    valid = ~np.isnan(result)
    result[valid] = np.clip(result[valid], t_min, t_max)
    return result


def validate_precipitation(
    p: NDArray[np.float64], p_max: float = 300.0,
) -> NDArray[np.float64]:
    """Clip precipitation: negative->0, >p_max->capped."""
    result = p.copy().astype(np.float64)
    result[result < 0] = 0.0
    return np.where(np.isnan(result), result, np.clip(result, 0.0, p_max))


def validate_wind(
    v: NDArray[np.float64], v_max: float = 60.0,
) -> NDArray[np.float64]:
    """Clip wind speed: NaN->0, negative->0, >v_max->capped."""
    result = np.nan_to_num(v.copy().astype(np.float64), nan=0.0)
    return np.clip(result, 0.0, v_max)


# ===========================================================================
# Section 3 -- Wet Snow Temperature Band
# ===========================================================================


def wet_snow_temp_band(
    t_mean: NDArray[np.float64],
    t_wet: float = 0.5,
    sigma: float = 1.5,
) -> NDArray[np.float64]:
    """Compute wet-snow temperature band.

    ``W_band(x,t) = exp(-(T_mean - T_wet)^2 / (2 * sigma^2))``

    Thin wrapper around
    :func:`foundation.phase.kernels.near_freezing_support` (a zero-centered
    Gaussian), shifted by ``t_wet`` via the input.
    """
    t = np.asarray(t_mean, dtype=np.float64)
    return np.clip(
        _phase_kernels.near_freezing_support(t - t_wet, sigma_c=max(sigma, 1e-6)),
        0.0, 1.0,
    )


# ===========================================================================
# Section 4 -- Phase Partition
# ===========================================================================


def snow_phase_fraction(
    t_mean: NDArray[np.float64],
    rain_thresh: float = 2.0,
    snow_thresh: float = -2.0,
) -> NDArray[np.float64]:
    """Compute snow fraction via linear ramp.

    f_snow = 1 at snow_thresh, 0 at rain_thresh, linear between.

    Args:
        t_mean: Mean temperature (C).
        rain_thresh: All-rain threshold (C).
        snow_thresh: All-snow threshold (C).

    Returns:
        Snow fraction [0, 1].
    """
    total_range = rain_thresh - snow_thresh
    if total_range < 1e-10:
        return np.where(t_mean <= snow_thresh, 1.0, 0.0)
    rain_frac = np.clip((t_mean - snow_thresh) / total_range, 0.0, 1.0)
    return 1.0 - rain_frac


def liquid_equivalent(
    precip: NDArray[np.float64],
    snow_fraction: NDArray[np.float64],
    swr: float = 0.1,
) -> NDArray[np.float64]:
    """Compute liquid-equivalent precipitation.

    P_liq = P * (1 - snow_fraction) + P * snow_fraction * swr

    Args:
        precip: Total precipitation (mm).
        snow_fraction: Snow fraction [0, 1].
        swr: Snow-to-water equivalent ratio.

    Returns:
        Liquid equivalent (mm, non-negative).
    """
    rain_frac = 1.0 - snow_fraction
    return np.maximum(precip * rain_frac + precip * snow_fraction * swr, 0.0)


# ===========================================================================
# Section 5 -- Wet Snow Precipitation
# ===========================================================================


def wet_snow_precipitation(
    precip: NDArray[np.float64],
    snow_fraction: NDArray[np.float64],
    wet_band: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute wet snow precipitation.

    P_ws(x,t) = P * snow_fraction * wet_band

    Args:
        precip: Total precipitation (mm).
        snow_fraction: Snow fraction [0, 1].
        wet_band: Wet-snow band score [0, 1].

    Returns:
        Wet snow precipitation (mm, non-negative).
    """
    return np.maximum(precip * snow_fraction * wet_band, 0.0)


# ===========================================================================
# Section 6 -- Sticking Efficiency
# ===========================================================================


def sticking_efficiency(
    wet_band: NDArray[np.float64],
    rh: NDArray[np.float64],
    wind: NDArray[np.float64],
    rh_threshold: float = 70.0,
    wind_optimal: float = 4.0,
    wind_max: float = 20.0,
) -> NDArray[np.float64]:
    """Compute snow sticking efficiency.

    eta_stick = wet_band * rh_score * wind_bell

    Args:
        wet_band: Wet-snow band score [0, 1].
        rh: Relative humidity (%).
        wind: Wind speed (m/s).
        rh_threshold: Minimum RH for significant sticking.
        wind_optimal: Optimal wind speed for accretion (m/s).
        wind_max: Max wind for normalization (m/s).

    Returns:
        Sticking efficiency [0, 1].
    """
    rh_score = np.clip((rh - rh_threshold) / (100.0 - rh_threshold + 1e-10), 0.0, 1.0)

    wind_norm = wind / (wind_max + 1e-10)
    opt_norm = wind_optimal / (wind_max + 1e-10)
    wind_bell = np.exp(-2.0 * (wind_norm - opt_norm) ** 2)
    wind_bell = np.clip(wind_bell, 0.0, 1.0)

    return np.clip(wet_band * rh_score * wind_bell, 0.0, 1.0)


# ===========================================================================
# Section 7 -- Wetness Retention
# ===========================================================================


def wetness_retention(
    rh: NDArray[np.float64],
    wet_band: NDArray[np.float64],
    rh_threshold: float = 70.0,
) -> NDArray[np.float64]:
    """Compute wetness retention.

    W_ret = rh_score * wet_band

    Args:
        rh: Relative humidity (%).
        wet_band: Wet-snow band score [0, 1].
        rh_threshold: Minimum RH for significant retention.

    Returns:
        Wetness retention [0, 1].
    """
    rh_score = np.clip((rh - rh_threshold) / (100.0 - rh_threshold + 1e-10), 0.0, 1.0)
    return np.clip(rh_score * wet_band, 0.0, 1.0)


# ===========================================================================
# Section 8 -- Snow Density Proxy
# ===========================================================================


def snow_density_factor(
    t_mean: NDArray[np.float64],
    rh: NDArray[np.float64],
    t_ref: float = 0.0,
    t_sigma: float = 5.0,
) -> NDArray[np.float64]:
    """Compute snow density proxy factor.

    ``rho_factor = NF(T_mean - T_ref; t_sigma) * rh_factor``

    High-density (wet, heavy) snow is most likely near 0 C with high RH.
    The Gaussian temperature kernel delegates to
    :func:`foundation.phase.kernels.near_freezing_support` (shifted by
    ``t_ref``); the RH factor is the simple ``rh/100`` cap.
    """
    t = np.asarray(t_mean, dtype=np.float64)
    temp_factor = _phase_kernels.near_freezing_support(
        t - t_ref, sigma_c=max(t_sigma, 1e-6),
    )
    rh_factor = np.clip(rh / 100.0, 0.0, 1.0)
    return np.clip(temp_factor * rh_factor, 0.0, 1.0)


# ===========================================================================
# Section 9 -- Snow Accretion Baseline
# ===========================================================================


def snow_baseline(
    p_ws_norm: NDArray[np.float64],
    sticking: NDArray[np.float64],
    retention: NDArray[np.float64],
    density_n: NDArray[np.float64],
    w1: float = 0.35,
    w2: float = 0.30,
    w3: float = 0.20,
    w4: float = 0.15,
) -> NDArray[np.float64]:
    """Compute snow accretion baseline favorability (additive form).

    S_base = w1*P_ws_norm + w2*sticking + w3*retention + w4*density_n

    Args:
        p_ws_norm: Normalized wet snow precipitation [0, 1].
        sticking: Sticking efficiency [0, 1].
        retention: Wetness retention [0, 1].
        density_n: Normalized snow density factor [0, 1].
        w1-w4: Component weights.

    Returns:
        Snow accretion baseline [0, 1].
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    total = w1 + w2 + w3 + w4
    result = (
        w1 * safe(p_ws_norm) + w2 * safe(sticking)
        + w3 * safe(retention) + w4 * safe(density_n)
    ) / max(total, 1e-10)
    return np.clip(result, 0.0, 1.0)


# ===========================================================================
# Section 10 -- Temporal Operators
# ===========================================================================


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(np.asarray(x, dtype=np.float64), window=window)


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(np.asarray(x, dtype=np.float64), window=window)


def rolling_max(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(np.asarray(x, dtype=np.float64), window=window)


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_exceedance_count`."""
    return _temporal_rolling.rolling_exceedance_count(
        np.asarray(x, dtype=np.float64), window=window, threshold=threshold,
    )


# ===========================================================================
# Section 11 -- Climatology and Anomaly
# ===========================================================================


def rolling_sum_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum_partial`.

    The *partial* variant: a plain trailing window is NaN for its first
    ``window - 1`` samples, the composite index reads that as zero, and the
    index then STEPS on the day the window fills.
    """
    return _temporal_rolling.rolling_sum_partial(x, window=window)


def rolling_exceedance_count_partial(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around ``foundation.temporal.rolling``'s partial counter.

    The *partial* variant: NaN through spin-up reads as zero exceedances in
    the composite index and steps it when the window fills.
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
# Section 12 -- Chronic Snow Functional
# ===========================================================================


def chronic_snow_functional(
    s_base: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_snow(x,t) = cumsum(S_base^kappa)``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative inputs are pre-clipped to 0 so the
    fractional exponent stays real-valued (matches the previous
    ``np.maximum(s_base, 0.0)`` contract).
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(s_base, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ===========================================================================
# Section 13 -- Hazard Index
# ===========================================================================


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid, clipped to +-500.

    Wrapper around :func:`foundation.numerics.kernels.logistic`. This hazard
    shipped with the simple form, which is NOT bitwise equal to the two-branch
    ``logistic_stable`` the other six use, so the delegation target is not
    interchangeable.
    """
    return _numerics_kernels.logistic(z)


def min_max_normalize(
    x: NDArray[np.float64], axis: int | None = None,
) -> NDArray[np.float64]:
    """Min-max normalize, over the whole array or along one axis.

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`;
    ``axis=-1`` is the per-series form a ``(n_cells, n_days)`` panel needs.
    """
    return _numerics_kernels.min_max_normalize(x, axis=axis)


def snow_water_equivalent(
    precip: NDArray[np.float64],
    snow_fraction: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Mass of snow that fell, in mm of water equivalent.

    ``SWE = P * snow_fraction`` - and deliberately NOT multiplied by the
    wet-snow band.

    Why that matters, measured
    --------------------------
    Snow LOAD on a structure is mass. Wet-snow adhesion near 0 C is one
    mechanism and the wet band describes it correctly, but a 40 cm dry
    snowfall at -8 C loads a span regardless of whether it sticks. Every
    strong term in the shipped composite was multiplied by that band -
    ``exp(-(T-0.5)^2 / (2*1.5^2))``, which is 0.0012 at -5 C - so the model
    was near-blind to the 28 % of reported snow events that occur below
    -5 C, and ``wet_snow_precipitation`` was exactly zero on 30 % of event
    days. The composite scored 0.667 against a two-line ``cold_and_wet``
    baseline's 0.920.

    ``snow_fraction`` here should come from the daily MINIMUM temperature -
    see :func:`snow_phase_fraction` and the pipeline's two partitions.
    """
    return np.maximum(
        np.asarray(precip, dtype=np.float64)
        * np.asarray(snow_fraction, dtype=np.float64),
        0.0,
    )


def snow_hazard_index(
    pws_n: NDArray[np.float64],
    stick_n: NDArray[np.float64],
    ret_n: NDArray[np.float64],
    cum_n: NDArray[np.float64],
    chronic_n: NDArray[np.float64],
    anom_n: NDArray[np.float64],
    swe_n: NDArray[np.float64] | None = None,
    d1: float = 0.0, d2: float = 0.0, d3: float = 0.0,
    d4: float = 0.0, d5: float = 0.0, d6: float = 0.0,
    d0: float = 1.0,
    scale: float = 6.0, center: float = 0.5,
) -> NDArray[np.float64]:
    """``H = sigma(scale * (z - center))`` over the weighted components.


    A SINGLE-TERM, FIXED-REFERENCE INDEX SKIPS THE SIGMOID. The sigmoid
    existed to map an UNBOUNDED weighted sum into [0, 1]. Once one term
    carries the whole weight and is normalised against a fixed physical
    reference and clipped, the input is already in [0, 1] and the sigmoid is
    a monotone relabel that only compresses - measured, it cost snow 0.018
    of average precision, soil 0.026 and ice 0.013, because a typical day
    sits in its flat tail. Snow's daily SWE against a 50 mm reference maps
    0-10 mm into 0.047-0.142, a tenth of the output range, where the direct
    value spreads them over 0.00-0.20. The ordering survives; the RESOLUTION
    does not, and average precision reads resolution.

    So in that case the index IS the normalised value: 0 means no hazard, 1
    means design load. The sigmoid is kept for the multi-term path, where a
    weighted sum of several terms still benefits from a soft bound.
    
    ``swe_n`` is the snow-water-equivalent term and now carries the whole
    weight; the six wet-snow terms are retained with zero weight. The
    defaults MIRROR
    :class:`~hazard_platform.hazards.snow.config.HazardIndexConfig` and a
    test asserts they still do - the wind kernel's defaults were left
    holding a retired weight set and only a direct caller would have seen
    the old model.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    z = (
        d1 * safe(pws_n) + d2 * safe(stick_n) + d3 * safe(ret_n)
        + d4 * safe(cum_n) + d5 * safe(chronic_n) + d6 * safe(anom_n)
    )
    if swe_n is not None:
        z = z + d0 * safe(swe_n)
    elif d0 != 0.0:
        raise ValueError(
            f"d0={d0} weights the snow-water-equivalent term but swe_n was "
            "not supplied. Refusing to score a weighted term that is "
            "absent, which would silently drop the only term that carries "
            "weight and return sigmoid(-center) everywhere."
        )
    # One live weight means z is already a bounded fraction of the
    # reference; see the note in the docstring.
    if sum(1 for w in (d0, d1, d2, d3, d4, d5, d6) if w > 0.0) == 1:
        return np.clip(z, 0.0, 1.0)
    return sigmoid(scale * (z - center))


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
