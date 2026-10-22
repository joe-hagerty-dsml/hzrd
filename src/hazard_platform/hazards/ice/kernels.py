"""Pure-Python computation kernels for the ice accretion hazard model.

After the foundation-first refactor (Phase 3f), env-physics primitives that
overlap with Level 1 / Level 2 foundation engines are thin wrappers around
the canonical implementations:

- ``freezing_opportunity``        -> Gaussian via ``foundation.phase.kernels.near_freezing_support`` + boosts
- ``rolling_sum / mean / max``    -> ``foundation.temporal.rolling.rolling_*``
- ``rolling_exceedance_count``    -> ``foundation.temporal.rolling.rolling_exceedance_count``
- ``chronic_icing_functional``    -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``

Ice-specific physics — validation, the icing-specific
``phase_fraction`` (linear T ramp between snow / rain thresholds — distinct
from the foundation sigmoid liquid-fraction), ``liquid_equivalent``
(rain + snow_water_ratio decomposition, distinct from
``foundation.phase.liquid_equivalent_precipitation`` which does P * f_liq),
``freezing_rain_fraction``, ``wetness_retention``, ``icing_efficiency``,
``icing_baseline``, monthly climatology + anomaly + percentile rank,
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
# Section 2 — Validation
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
    """Clip wind speed: negative->0, >v_max->capped."""
    result = np.nan_to_num(v.copy().astype(np.float64), nan=0.0)
    return np.clip(result, 0.0, v_max)


# ===========================================================================
# Section 3 — Freezing Opportunity
# ===========================================================================


def freezing_opportunity(
    t_mean: NDArray[np.float64],
    t_min: NDArray[np.float64],
    t_max: NDArray[np.float64],
    t0: float = 0.0,
    sigma: float = 2.5,
    cross_boost: float = 0.2,
    straddle_boost: float = 0.15,
) -> NDArray[np.float64]:
    """Compute freezing opportunity.

    ``F_opp(x,t) = NF(T_mean - T0; sigma) + cross_boost + straddle_boost``

    The Gaussian core delegates to
    :func:`foundation.phase.kernels.near_freezing_support` (which assumes
    a zero-centered bell), shifted by ``t0`` via the input. The two ice-
    specific boosts (cross-freezing and diurnal-straddle) are then added
    and the result is clipped to ``[0, 1]``.

    Args:
        t_mean: Mean temperature (C).
        t_min: Min temperature (C).
        t_max: Max temperature (C).
        t0: Center temperature for Gaussian.
        sigma: Width parameter (>0).
        cross_boost: Boost when Tmin < 0.
        straddle_boost: Boost when diurnal range straddles 0.

    Returns:
        Freezing opportunity [0, 1].
    """
    t = np.asarray(t_mean, dtype=np.float64)
    f_opp = _phase_kernels.near_freezing_support(t - t0, sigma_c=max(sigma, 1e-6))

    # Boost when actual freezing occurred
    f_opp = f_opp + np.where(t_min < 0.0, cross_boost, 0.0)
    # Boost when day straddles freeze point
    f_opp = f_opp + np.where((t_min < 0.0) & (t_max > 0.0), straddle_boost, 0.0)

    return np.clip(f_opp, 0.0, 1.0)


# ===========================================================================
# Section 4 — Near-Freezing Precipitation
# ===========================================================================


def near_freezing_precipitation(
    p_liq: NDArray[np.float64],
    f_opp: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute near-freezing precipitation.

    P_nf(x,t) = P_liq(x,t) * F_opp(x,t)

    Args:
        p_liq: Liquid-equivalent precipitation (mm).
        f_opp: Freezing opportunity [0, 1].

    Returns:
        Near-freezing precipitation (mm, non-negative).
    """
    return np.maximum(p_liq * f_opp, 0.0)


# ===========================================================================
# Section 5 — Liquid-Equivalent Precipitation
# ===========================================================================


def phase_fraction(
    t_mean: NDArray[np.float64],
    rain_thresh: float = 2.0,
    snow_thresh: float = -2.0,
) -> NDArray[np.float64]:
    """Compute icing-relevant liquid fraction.

    f_phase = linear ramp from 0 (all snow) at snow_thresh to 1 (all rain) at rain_thresh.

    Args:
        t_mean: Mean temperature (C).
        rain_thresh: All-rain threshold (C).
        snow_thresh: All-snow threshold (C).

    Returns:
        Rain fraction [0, 1].
    """
    total_range = rain_thresh - snow_thresh
    if total_range < 1e-10:
        return np.where(t_mean >= rain_thresh, 1.0, 0.0)
    return np.clip((t_mean - snow_thresh) / total_range, 0.0, 1.0)


def liquid_equivalent_precipitation(
    precip: NDArray[np.float64],
    rain_fraction: NDArray[np.float64],
    snow_water_ratio: float = 0.1,
) -> NDArray[np.float64]:
    """Compute liquid-equivalent precipitation.

    P_liq = P * rain_fraction + P * (1 - rain_fraction) * snow_water_ratio

    Args:
        precip: Total precipitation (mm).
        rain_fraction: Rain fraction [0, 1].
        snow_water_ratio: Snow-to-water equivalent ratio.

    Returns:
        Liquid equivalent (mm, non-negative).
    """
    snow_fraction = 1.0 - rain_fraction
    return np.maximum(precip * rain_fraction + precip * snow_fraction * snow_water_ratio, 0.0)


def freezing_rain_fraction(
    t_mean: NDArray[np.float64],
    rain_fraction: NDArray[np.float64],
    fr_min: float = -3.0,
    fr_max: float = 1.0,
) -> NDArray[np.float64]:
    """Compute freezing rain fraction.

    Args:
        t_mean: Mean temperature (C).
        rain_fraction: Rain fraction [0, 1].
        fr_min: Lower bound of freezing-rain band.
        fr_max: Upper bound of freezing-rain band.

    Returns:
        Freezing rain fraction [0, 1].
    """
    mask = (t_mean >= fr_min) & (t_mean <= fr_max)
    return np.where(mask, rain_fraction * 0.8, 0.0)


# ===========================================================================
# Section 6 — Wetness Retention
# ===========================================================================


def wetness_retention(
    rh: NDArray[np.float64],
    f_opp: NDArray[np.float64],
    rh_threshold: float = 70.0,
) -> NDArray[np.float64]:
    """Compute wetness retention.

    W_ret = g1(RH_norm) * g2(F_opp)

    Args:
        rh: Relative humidity (%).
        f_opp: Freezing opportunity [0, 1].
        rh_threshold: Minimum RH for significant retention.

    Returns:
        Wetness retention [0, 1].
    """
    rh_score = np.clip((rh - rh_threshold) / (100.0 - rh_threshold + 1e-10), 0.0, 1.0)
    return np.clip(rh_score * f_opp, 0.0, 1.0)


# ===========================================================================
# Section 7 — Icing Efficiency
# ===========================================================================


def icing_efficiency(
    f_opp: NDArray[np.float64],
    rh: NDArray[np.float64],
    wind: NDArray[np.float64],
    rh_threshold: float = 70.0,
    wind_optimal: float = 5.0,
    wind_max: float = 20.0,
) -> NDArray[np.float64]:
    """Compute icing efficiency.

    eta_ice = h1(F_opp) * h2(RH_norm) * h3(V_norm)

    h3 is bell-shaped: peak at wind_optimal, drops at high wind.

    Args:
        f_opp: Freezing opportunity [0, 1].
        rh: Relative humidity (%).
        wind: Wind speed (m/s).
        rh_threshold: Minimum RH.
        wind_optimal: Optimal wind speed (m/s).
        wind_max: Max wind for normalization.

    Returns:
        Icing efficiency [0, 1].
    """
    rh_score = np.clip((rh - rh_threshold) / (100.0 - rh_threshold + 1e-10), 0.0, 1.0)

    wind_norm = wind / (wind_max + 1e-10)
    opt_norm = wind_optimal / (wind_max + 1e-10)
    wind_score = np.exp(-2.0 * (wind_norm - opt_norm) ** 2)
    wind_score = np.clip(wind_score, 0.0, 1.0)

    return np.clip(f_opp * rh_score * wind_score, 0.0, 1.0)


# ===========================================================================
# Section 8 — Icing Baseline Favorability
# ===========================================================================


def icing_baseline(
    p_nf_norm: NDArray[np.float64],
    w_ret: NDArray[np.float64],
    eta: NDArray[np.float64],
    w1: float = 0.40,
    w2: float = 0.25,
    w3: float = 0.35,
) -> NDArray[np.float64]:
    """Compute icing baseline favorability (additive form).

    I_base = w1*P_nf_norm + w2*W_ret + w3*eta_ice

    Args:
        p_nf_norm: Normalized near-freezing precipitation [0, 1].
        w_ret: Wetness retention [0, 1].
        eta: Icing efficiency [0, 1].
        w1-w3: Component weights.

    Returns:
        Icing baseline [0, 1].
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    total = w1 + w2 + w3
    result = (w1 * safe(p_nf_norm) + w2 * safe(w_ret) + w3 * safe(eta)) / max(total, 1e-10)
    return np.clip(result, 0.0, 1.0)


# ===========================================================================
# Section 9 — Temporal Operators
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
# Section 10 — Climatology and Anomaly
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
# Section 12 — Chronic Icing Functional
# ===========================================================================


def chronic_icing_functional(
    i_base: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_ice(x,t) = cumsum(I_base^kappa)``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative inputs are pre-clipped to 0 so the
    fractional exponent stays real-valued (matches the previous
    ``np.maximum(i_base, 0.0)`` contract).
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(i_base, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ===========================================================================
# Section 13 — Hazard Index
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


def ice_hazard_index(
    pnf_n: NDArray[np.float64],
    wret_n: NDArray[np.float64],
    eta_n: NDArray[np.float64],
    cum_n: NDArray[np.float64],
    chronic_n: NDArray[np.float64],
    anom_n: NDArray[np.float64],
    radial_n: NDArray[np.float64] | None = None,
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
    
    ``radial_n`` is the normalised Jones-1998 radial ice thickness and now
    carries the whole weight. The six blended terms are retained at zero
    weight - they remain correct descriptions of the icing process and are
    still emitted as gold.

    The reason, measured on 163,440 county-days over 120 counties against
    NOAA Storm Events ice storms: ``radial_ice_mm`` scores **0.9188** alone
    while the six-term blend scores **0.7548**. The composite was
    destroying 0.164 of AUC from its own best physics - the fourth time
    that pattern has been found here, after wind, soil and snow.

    The defaults MIRROR
    :class:`~hazard_platform.hazards.ice.config.HazardIndexConfig`, and a
    test asserts they still do.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    if radial_n is None and d0 != 0.0:
        raise ValueError(
            f"d0={d0} weights the radial-ice term but radial_n was not "
            "supplied. Refusing to score a weighted term that is absent: "
            "the index would return sigmoid(-center) everywhere, a constant "
            "that reads as plausible low hazard rather than as an error."
        )
    z = (
        d1 * safe(pnf_n) + d2 * safe(wret_n) + d3 * safe(eta_n)
        + d4 * safe(cum_n) + d5 * safe(chronic_n) + d6 * safe(anom_n)
    )
    if radial_n is not None:
        z = z + d0 * safe(radial_n)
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
