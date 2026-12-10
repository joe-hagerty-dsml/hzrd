"""Pure-Python computation kernels for the thermal stress hazard model.

After the foundation-first refactor (Phase 3d), primitives that overlap
with Level 1 / Level 2 foundation engines are thin wrappers around the
canonical implementations:

- ``mean_temperature``                  -> ``foundation.energy_balance.kernels.mean_temperature``
- ``diurnal_range``                     -> ``foundation.energy_balance.kernels.diurnal_range`` (post-clipped)
- ``rolling_sum``                       -> ``foundation.temporal.rolling.rolling_sum``
- ``rolling_mean``                      -> ``foundation.temporal.rolling.rolling_mean``
- ``rolling_count_true``                -> ``foundation.temporal.rolling.rolling_sum_partial`` (over float indicator)
- ``rolling_sum_partial`` / ``rolling_mean_partial``
                                       -> ``foundation.temporal.rolling.*_partial``
- ``chronic_cycle_functional``          -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``
- ``chronic_baseline_functional``       -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``

Thermal-specific physics — validation, HDD/CDD, hot/cold/extreme/hard-freeze
indicators, solar_thermal_loading (rad+T+VPD composite), freeze-thaw
indicator, thermal-baseline favorability, cell-local monthly climatology
+ anomaly + percentile rank, normalization, hazard index — stays here.
The monthly-climatology block remains local because the foundation
Climatology engine is currently silver-observation-only.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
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


def validate_radiation(
    r: NDArray[np.float64], r_max: float = 500.0,
) -> NDArray[np.float64]:
    """Clip radiation: negative->0, >r_max->capped."""
    result = np.clip(np.nan_to_num(r, nan=0.0), 0.0, r_max)
    return result


# ===========================================================================
# Section 3 — Core Derived Quantities (delegate to foundation.energy_balance)
# ===========================================================================


def mean_temperature(
    t_min: NDArray[np.float64], t_max: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``T_mean = 0.5 * (T_min + T_max)``.

    Wrapper around :func:`foundation.energy_balance.kernels.mean_temperature`.
    """
    return _eb_kernels.mean_temperature(t_min, t_max)


def diurnal_range(
    t_min: NDArray[np.float64], t_max: NDArray[np.float64],
    clip_max: float = 40.0,
) -> NDArray[np.float64]:
    """``DeltaT = T_max - T_min`` clipped to ``[0, clip_max]``.

    Wraps :func:`foundation.energy_balance.kernels.diurnal_range` (which
    returns the raw, signed difference) and applies the thermal-specific
    non-negative + upper-bound clip.
    """
    return np.clip(_eb_kernels.diurnal_range(t_min, t_max), 0.0, clip_max)


# ===========================================================================
# Section 4 — Heating / Cooling Degree Support
# ===========================================================================


def heating_degree_days(
    t_mean: NDArray[np.float64], base_c: float = 18.3,
) -> NDArray[np.float64]:
    """HDD(x,t) = max(0, T_base_heat - T_mean)."""
    return np.maximum(base_c - t_mean, 0.0)


def cooling_degree_days(
    t_mean: NDArray[np.float64], base_c: float = 18.3,
) -> NDArray[np.float64]:
    """CDD(x,t) = max(0, T_mean - T_base_cool)."""
    return np.maximum(t_mean - base_c, 0.0)


# ===========================================================================
# Section 5 — Hot / Cold Threshold States
# ===========================================================================


def hot_day_indicator(
    t_max: NDArray[np.float64], threshold_c: float = 32.2,
) -> NDArray[np.bool_]:
    """I_hot(x,t) = 1[T_max > T_hot_threshold]."""
    return t_max > threshold_c


def freeze_indicator(
    t_min: NDArray[np.float64], threshold_c: float = 0.0,
) -> NDArray[np.bool_]:
    """I_freeze(x,t) = 1[T_min < T_freeze_threshold]."""
    return t_min < threshold_c


def extreme_hot_indicator(
    t_max: NDArray[np.float64], threshold_c: float = 37.8,
) -> NDArray[np.bool_]:
    """I_extreme_hot(x,t) = 1[T_max > T_extreme_hot]."""
    return t_max > threshold_c


def hard_freeze_indicator(
    t_min: NDArray[np.float64], threshold_c: float = -6.7,
) -> NDArray[np.bool_]:
    """I_hard_freeze(x,t) = 1[T_min < T_hard_freeze]."""
    return t_min < threshold_c


# ===========================================================================
# Section 6 — Solar Thermal Loading
# ===========================================================================


def solar_thermal_loading(
    radiation: NDArray[np.float64],
    t_mean: NDArray[np.float64],
    vpd: NDArray[np.float64],
    w_rad: float = 0.50,
    w_temp: float = 0.35,
    w_vpd: float = 0.15,
) -> NDArray[np.float64]:
    """Q_solar(x,t) = w_rad*Rad_n + w_temp*T_n + w_vpd*VPD_n.

    All components are min-max normalized before weighting.
    Bounded [0, 1]. Thermal-specific composite (not the same as
    ``foundation.energy_balance.solar_warming_support``, which doesn't
    take VPD).
    """
    total = w_rad + w_temp + w_vpd
    q = (
        w_rad * _safe_normalize(radiation)
        + w_temp * _safe_normalize(t_mean)
        + w_vpd * _safe_normalize(vpd)
    )
    if total > 0:
        q = q / total
    return np.clip(q, 0.0, 1.0)


# ===========================================================================
# Section 7 — Thermal Cycle Support
# ===========================================================================


def freeze_thaw_cycle(
    t_min: NDArray[np.float64], t_max: NDArray[np.float64],
    threshold_c: float = 0.0,
) -> NDArray[np.bool_]:
    """Freeze-thaw cycle: Tmin < threshold AND Tmax > threshold."""
    return (t_min < threshold_c) & (t_max > threshold_c)


def chronic_cycle_functional(
    delta_t: NDArray[np.float64], kappa: float = 1.3,
) -> NDArray[np.float64]:
    """C_cycle_cum(x,t) = cumsum(DeltaT^kappa).

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative ``delta_t`` is clipped to 0 so the
    fractional exponent stays real-valued (matching the previous
    in-package contract).
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(delta_t, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ===========================================================================
# Section 8 — Baseline Thermal Favorability
# ===========================================================================


def thermal_baseline_favorability(
    t_mean_n: NDArray[np.float64],
    delta_t_n: NDArray[np.float64],
    q_solar_n: NDArray[np.float64],
    cdd_n: NDArray[np.float64],
    hdd_n: NDArray[np.float64],
    b1: float = 0.25, b2: float = 0.20, b3: float = 0.20,
    b4: float = 0.20, b5: float = 0.15,
) -> NDArray[np.float64]:
    """T_base = b1*T_n + b2*DT_n + b3*Q_n + b4*CDD_n + b5*HDD_n.

    All inputs should be pre-normalized [0,1].
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    return (
        b1 * safe(t_mean_n)
        + b2 * safe(delta_t_n)
        + b3 * safe(q_solar_n)
        + b4 * safe(cdd_n)
        + b5 * safe(hdd_n)
    )


# ===========================================================================
# Section 9 — Temporal Operators (delegate to foundation.temporal.rolling)
# ===========================================================================


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(np.asarray(x, dtype=np.float64), window=window)


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(np.asarray(x, dtype=np.float64), window=window)


def rolling_count_true(
    indicator: NDArray[np.bool_], window: int,
) -> NDArray[np.float64]:
    """Rolling count of True samples, over PARTIAL windows during spin-up.

    Delegates to
    :func:`foundation.temporal.rolling.rolling_sum_partial` rather than
    ``rolling_sum``. The *partial* variant is required rather than
    preferred: these counts feed the composite index through
    ``HazardIndexConfig.c4_hot`` and ``c5_freeze``, and a plain trailing
    count is NaN for its first ``window - 1`` samples. The composite reads
    that as zero hot days, so the index STEPS UP on the day the 30-day
    window first fills - an artifact of how much record precedes a day
    rather than of its weather. Measured at 0.27 of index before the fix,
    against ~0.001 for an ordinary day.
    """
    return _temporal_rolling.rolling_sum_partial(
        np.asarray(indicator, dtype=np.float64), window=window,
    )


def rolling_sum_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum_partial`."""
    return _temporal_rolling.rolling_sum_partial(x, window=window)


def rolling_mean_partial(
    x: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean_partial`."""
    return _temporal_rolling.rolling_mean_partial(x, window=window)


# ===========================================================================
# Section 10 — Climatology and Anomaly
# ===========================================================================
#
# TODO (Phase 3 follow-up): when the foundation Climatology engine is
# extended to accept arbitrary derived series (not just silver
# observations), this block can delegate to it and be removed.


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
# Section 12 — Chronic Thermal Fatigue
# ===========================================================================


def chronic_baseline_functional(
    t_base: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """D_thermal(x,t) = cumsum(T_base^kappa).

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative inputs are clipped to 0 so the
    fractional exponent stays real-valued.
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(t_base, dtype=np.float64), nan=0.0), 0.0,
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


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Domain-wide min-max normalization to [0, 1].

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`.
    """
    return _numerics_kernels.min_max_normalize(x)


def thermal_heat_index_score(
    tmean_n: NDArray[np.float64],
    solar_n: NDArray[np.float64],
    hot_n: NDArray[np.float64],
    cumulative_n: NDArray[np.float64],
    h1: float = 1.0, h2: float = 0.0, h3: float = 0.0, h4: float = 0.0,
    scale: float = 6.0, center: float = 0.5,
) -> NDArray[np.float64]:
    """Heat-stress index: ``sigma(scale * (z - center))``, HIGH when hot.

    Separate from the cold index, and that separation is the whole point.
    A single thermal index has to rank both the hottest and the coldest
    days at its top, and cannot: measured against NOAA Storm Events,
    ``mean_temperature`` scores **0.9783** on Excessive Heat and **0.0584**
    on Extreme Cold - the same column is a near-perfect predictor of one
    and a near-perfect ANTI-predictor of the other.

    So the shipped single index was a compromise that lost to both
    specialised baselines: 0.886 against ``temperature_max_c``'s 0.976 on
    heat, and 0.847 against ``-temperature_min_c``'s 0.947 on cold. Split,
    the heat arm reaches **0.9721** out-of-fold against the baseline's
    0.9590 - ahead by +0.0131 in 6 of 7 yearly folds.

    The separation is also the physically honest one. Heat stress is sag,
    annealing and ampacity derating; cold stress is contraction and
    embrittlement. They are different mechanisms with different thresholds
    and no reason to share a scalar.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    z = (
        h1 * safe(tmean_n) + h2 * safe(solar_n)
        + h3 * safe(hot_n) + h4 * safe(cumulative_n)
    )
    return sigmoid(scale * (z - center))


def thermal_cold_index_score(
    neg_tmean_n: NDArray[np.float64],
    freeze_n: NDArray[np.float64],
    c1: float = 1.0, c2: float = 0.0,
    scale: float = 6.0, center: float = 0.5,
) -> NDArray[np.float64]:
    """Cold-stress index: ``sigma(scale * (z - center))``, HIGH when cold.

    ``neg_tmean_n`` is a normalised COLD magnitude - the temperature term
    enters negated, so the index rises as it gets colder. That sign is the
    structural fix; see :func:`thermal_heat_index_score`.

    Measured end to end the cold arm reaches 0.936 against
    ``-temperature_min_c``'s 0.947 - behind on AUC by 0.011 - while its
    average precision is 0.0561 against 0.0217, more than double. Far above
    the combined index's 0.847 either way. Reported as a split verdict
    rather than rounded into a victory.

    ``neg_tmean_n`` IS NOW NEGATED WIND CHILL, not negated mean
    temperature. The label is literally "Extreme Cold/Wind Chill" and this
    arm was scored on a quantity that ignored the wind half of its own
    name, because the pipeline did not read wind at all.

    MEASURED BOTH WAYS ON ONE FOOTPRINT, with the old form retained as
    ``thermal_cold_hazard_index_tmean`` so the delta is attributable -
    49 events, and every column is the same run::

        predictor                         AUC      AP   by_year  by_state
        neg_wind_chill_c   (baseline)   0.904  0.0502     0.913     0.954
        neg_temperature_min_c (base)    0.899  0.0345     0.910     0.953
        cold arm, wind chill            0.892  0.0550     0.913     0.943
        temperature_extremity (base)    0.881  0.0345     0.885     0.930
        cold arm, mean temperature      0.874  0.0422     0.906     0.939

    Wind chill improves the arm on EVERY statistic - AUC +0.018, average
    precision +0.0128 which is nearly a third, by-year +0.007, by-state
    +0.004 - and it confirms the raw quantity is the better one, beating
    bare ``-t_min`` by +0.005 AUC and +0.0157 AP.

    THE ARM STILL DOES NOT EARN ITSELF, and that is the verdict. On the
    blocked statistic the tier is computed from it reaches 0.943 against
    the 0.954 of the wind chill it is BUILT FROM - behind by 0.011 - so
    thermal stays T0. The sixth composite in this repository to lose to
    its own best single input.

    The one place it leads is average precision, where its 0.0550 is the
    best of all six predictors including both baselines. With 49 events in
    the frame that is the statistic that notices the rare cases, and the
    split is reported as a split rather than rounded into a victory -
    exactly as the previous measurement of this arm was.

    STILL NOT ADDRESSED: the only cold term besides the magnitude is a
    THIRTY-DAY freeze count, far too slow for a daily event label, so
    there is still no same-day cold term other than the magnitude itself.
    And this arm min-maxes its input over the run, so its absolute values
    are not comparable across calls - the comparability defect fixed for
    seven other hazards and still live here.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    z = c1 * safe(neg_tmean_n) + c2 * safe(freeze_n)
    return sigmoid(scale * (z - center))


def thermal_hazard_index(
    tmean_n: NDArray[np.float64],
    diurnal_n: NDArray[np.float64],
    solar_n: NDArray[np.float64],
    hot_n: NDArray[np.float64],
    freeze_n: NDArray[np.float64],
    cumulative_n: NDArray[np.float64],
    chronic_n: NDArray[np.float64],
    anomaly_n: NDArray[np.float64],
    c1: float = 0.15, c2: float = 0.10, c3: float = 0.10,
    c4: float = 0.15, c5: float = 0.15, c6: float = 0.15,
    c7: float = 0.10, c8: float = 0.10,
    scale: float = 6.0, center: float = 0.5,
) -> NDArray[np.float64]:
    """H(x,t) = sigma(scale * (z - center)).

    z = sum(ci * Xi) for 8 components.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    z = (
        c1 * safe(tmean_n)
        + c2 * safe(diurnal_n)
        + c3 * safe(solar_n)
        + c4 * safe(hot_n)
        + c5 * safe(freeze_n)
        + c6 * safe(cumulative_n)
        + c7 * safe(chronic_n)
        + c8 * safe(anomaly_n)
    )
    return sigmoid(scale * (z - center))


# ===========================================================================
# Shared Utilities
# ===========================================================================


def _safe_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Min-max normalize along the time (last) axis, handling edge cases.

    A 1-D series normalizes over itself, exactly as before. A 2-D
    ``(n_cells, n_days)`` panel normalizes **each cell against its own
    range**, which is what keeps panel results identical to per-cell
    ones - pooling the whole panel would make one cell's extremes move
    another cell's normalized values.

    Edge cases match the original series behaviour per row: an all-NaN
    row returns all zeros, and a constant row returns 0.5 where valid
    and NaN where not.
    """
    arr = np.asarray(x, dtype=np.float64)
    nan_mask = np.isnan(arr)
    # nanmin/nanmax warn on all-NaN rows; substitute infinities instead.
    x_min = np.where(nan_mask, np.inf, arr).min(axis=-1, keepdims=True)
    x_max = np.where(nan_mask, -np.inf, arr).max(axis=-1, keepdims=True)
    denom = x_max - x_min
    degenerate = denom < 1e-10
    scaled = np.clip((arr - x_min) / np.where(degenerate, 1.0, denom), 0.0, 1.0)
    out = np.where(degenerate, np.where(nan_mask, np.nan, 0.5), scaled)
    all_nan = nan_mask.all(axis=-1, keepdims=True)
    return np.where(all_nan, 0.0, out)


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
