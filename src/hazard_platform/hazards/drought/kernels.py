"""Pure-numpy kernels for the Drought hazard model.

The drought hazard is a foundation-consuming greenfield model: the daily
ET0, daily CWD, antecedent precipitation, soil-dryness persistence, shrink-
swell susceptibility, and all rolling primitives come from foundation
canonicals. Drought-specific physics — the per-cell, per-month SPEI z-score
(climatology engine is silver-only and can't yet consume derived series),
the desiccation favorability composite, the shrink-swell exposure
modulation, the chronic functional, and the composite hazard index — lives
here.

Foundation delegations
----------------------

- ``reference_et_hargreaves``          -> ``foundation.energy_balance.kernels.reference_et_hargreaves``
- ``climatic_water_deficit``           -> ``foundation.hydrology.kernels.climatic_water_deficit``
- ``antecedent_precipitation``         -> ``foundation.hydrology.kernels.antecedent_precipitation``
- ``wetness_persistence``              -> ``foundation.hydrology.kernels.wetness_persistence``
- ``shrink_swell_susceptibility``      -> ``foundation.soil_state.kernels.shrink_swell_susceptibility``
- ``rolling_sum / mean``               -> ``foundation.temporal.rolling.rolling_*``
- ``chronic_drought_functional``       -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.energy_balance import kernels as _eb_kernels
from hazard_platform.foundation.hydrology import kernels as _hydro_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.soil_state import kernels as _soil_state_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling

# ===========================================================================
# Section 1 — Validation
# ===========================================================================


def validate_range(
    x: NDArray[np.float64], lo: float, hi: float,
) -> NDArray[np.float64]:
    """Coerce values outside ``[lo, hi]`` to NaN."""
    out = np.asarray(x, dtype=np.float64).copy()
    mask = (out < lo) | (out > hi)
    out[mask] = np.nan
    return out


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid, clipped to +-500.

    Wrapper around :func:`foundation.numerics.kernels.logistic`. This hazard
    shipped with the simple form, which is NOT bitwise equal to the two-branch
    ``logistic_stable`` the other six use, so the delegation target is not
    interchangeable.
    """
    return _numerics_kernels.logistic(z)


# ===========================================================================
# Section 2 — ET0 + CWD (foundation delegates)
# ===========================================================================


def reference_et_hargreaves(
    t_mean_c: NDArray[np.float64],
    t_min_c: NDArray[np.float64],
    t_max_c: NDArray[np.float64],
    ra_mj_m2_day: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.energy_balance.kernels.reference_et_hargreaves`."""
    return _eb_kernels.reference_et_hargreaves(
        t_mean_c=np.asarray(t_mean_c, dtype=np.float64),
        t_min_c=np.asarray(t_min_c, dtype=np.float64),
        t_max_c=np.asarray(t_max_c, dtype=np.float64),
        extraterrestrial_radiation_mj_m2_day=np.asarray(ra_mj_m2_day, dtype=np.float64),
    )


def climatic_water_deficit(
    et0_mm: NDArray[np.float64], p_eff_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.hydrology.kernels.climatic_water_deficit`."""
    return _hydro_kernels.climatic_water_deficit(
        np.asarray(et0_mm, dtype=np.float64),
        np.asarray(p_eff_mm, dtype=np.float64),
    )


# ===========================================================================
# Section 3 — Antecedent precipitation + soil-dryness persistence (delegates)
# ===========================================================================


def antecedent_precipitation(
    precip_mm: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around ``hydrology.kernels.antecedent_precipitation_partial``.

    The *partial* variant, so the 30- and 90-day antecedent totals are
    defined from day one rather than after one and three months.
    """
    return _hydro_kernels.antecedent_precipitation_partial(
        np.asarray(precip_mm, dtype=np.float64), window=window,
    )


def wetness_persistence(
    saturation: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Wrapper around ``hydrology.kernels.wetness_persistence_partial``.

    The *partial* variant. This one propagates widely: dryness persistence is
    its complement, and shrink-swell exposure multiplies that, so a NaN here
    blanked three index terms through the whole spin-up.
    """
    return _hydro_kernels.wetness_persistence_partial(
        np.asarray(saturation, dtype=np.float64), window=window,
    )


def soil_dryness_persistence(
    saturation: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """``1 - rolling_mean(saturation, k)`` in ``[0, 1]``.

    Dryness is the complement of foundation's wetness persistence. NaN
    inputs propagate (rolling_mean returns NaN; ``1 - NaN`` is NaN).
    """
    return np.clip(1.0 - wetness_persistence(saturation, window=window), 0.0, 1.0)


# ===========================================================================
# Section 4 — Cumulative CWD windows (rolling_sum delegate)
# ===========================================================================


def cumulative_cwd(
    cwd_mm: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """Trailing windowed sum of daily CWD (mm), over PARTIAL windows.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_sum_partial`.

    The *partial* variant is required rather than preferred. The 30-day
    deficit feeds the composite index, and the 90-day one feeds SPEI: a plain
    trailing window is NaN for its first ``window - 1`` samples, so the
    long-window drought signals were undefined for the first *six months* of
    any record and the index stepped as each window filled.
    """
    return _temporal_rolling.rolling_sum_partial(
        np.asarray(cwd_mm, dtype=np.float64), window=window,
    )


# ===========================================================================
# Section 5 — SPEI-style standardized P-PET anomaly (local)
# ===========================================================================
#
# Per-cell, per-calendar-month z-score of the windowed deficit
# ``D_k = rolling_sum(P - PET, k)``. Stays local because the foundation
# Climatology engine is currently silver-observation-only and cannot
# consume arbitrary derived series.


def windowed_deficit(
    precip_mm: NDArray[np.float64],
    et0_mm: NDArray[np.float64],
    window: int,
) -> NDArray[np.float64]:
    """``D_k(t) = rolling_sum(P - PET, k)`` (mm, can be negative).

    Negative means surplus; positive means deficit (when sign convention
    is flipped). Implementation keeps the natural ``P - PET`` sign so
    larger values = wetter. SPEI then negates so larger values = drier.

    Accumulated over PARTIAL windows during spin-up, with the head **scaled**
    to the full window at the observed rate
    (:func:`foundation.temporal.rolling.rolling_sum_partial_scaled`).

    Both halves of that matter. Partial windows are needed because the plain
    form left ``spei_90d`` undefined for three months and ``spei_365d`` for a
    year, and SPEI is the largest single term in the drought index. The
    scaling is needed because this is the one quantity here that gets
    **z-scored**: an unscaled partial sum ramps, and a within-month z-score
    of a ramp is a monthly sawtooth that reset SPEI across its whole range
    and moved the index 0.20 at a month boundary.
    """
    p = np.asarray(precip_mm, dtype=np.float64)
    pet = np.asarray(et0_mm, dtype=np.float64)
    return _temporal_rolling.rolling_sum_partial_scaled(p - pet, window=window)


def monthly_mean(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Per-calendar-month mean across the full series (NaN-aware)."""
    arr = np.asarray(values, dtype=np.float64)
    out: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(arr)
        out[m] = float(np.mean(arr[mask])) if np.any(mask) else 0.0
    return out


def monthly_std(
    values: NDArray[np.float64],
    months: NDArray[np.int32],
    min_obs: int = 2,
) -> dict[int, float]:
    """Per-calendar-month std (returns 1.0 when undersampled)."""
    arr = np.asarray(values, dtype=np.float64)
    out: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(arr)
        out[m] = float(np.std(arr[mask])) if int(np.sum(mask)) >= min_obs else 1.0
    return out


def spei(
    deficit_window: NDArray[np.float64],
    months: NDArray[np.int32],
    *,
    min_obs_for_std: int = 2,
    clip_min: float = -5.0,
    clip_max: float = 5.0,
) -> NDArray[np.float64]:
    """SPEI z-score on a windowed deficit series.

    ``SPEI(t) = -(D_k(t) - mu_clim_month(t)) / sigma_clim_month(t)``

    The negation makes "drier than normal" a positive number, matching
    the standard SPEI convention (USDM / EDDI agree on this sign).
    """
    arr = np.asarray(deficit_window, dtype=np.float64)
    clim_mean = monthly_mean(arr, months)
    clim_std = monthly_std(arr, months, min_obs=min_obs_for_std)
    out = np.full_like(arr, np.nan)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        m = int(months[i])
        mu = clim_mean.get(m, 0.0)
        sigma = max(clim_std.get(m, 1.0), 1e-6)
        out[i] = -(arr[i] - mu) / sigma
    return np.clip(out, clip_min, clip_max)


# ===========================================================================
# Section 6 — Shrink-swell exposure (foundation delegate + modulation)
# ===========================================================================


def shrink_swell_susceptibility(
    clay_fraction: NDArray[np.float64],
    *,
    clay_threshold: float, clay_scale: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.soil_state.kernels.shrink_swell_susceptibility`."""
    return _soil_state_kernels.shrink_swell_susceptibility(
        np.asarray(clay_fraction, dtype=np.float64),
        clay_threshold=clay_threshold, clay_scale=clay_scale,
    )


def shrink_swell_exposure(
    susceptibility: NDArray[np.float64],
    dryness: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``Exposure = static_susceptibility * dynamic_dryness`` in ``[0, 1]``.

    The static clay-driven susceptibility multiplies a [0, 1] dryness
    signal. Susceptible cells under wet conditions contribute 0;
    susceptible cells under deep drought contribute up to 1.
    """
    sus = np.clip(np.asarray(susceptibility, dtype=np.float64), 0.0, 1.0)
    dry = np.clip(np.asarray(dryness, dtype=np.float64), 0.0, 1.0)
    return np.clip(sus * dry, 0.0, 1.0)


# ===========================================================================
# Section 7 — Desiccation favorability (local composite)
# ===========================================================================


def precipitation_deficit_indicator(
    antecedent_p_mm: NDArray[np.float64],
    *,
    deficit_threshold_mm: float = 20.0,
) -> NDArray[np.float64]:
    """``[0, 1]`` deficit indicator: 0 at threshold, 1 at zero precip.

    Smooth, monotonic, bounded.
    """
    p = np.maximum(np.asarray(antecedent_p_mm, dtype=np.float64), 0.0)
    denom = max(deficit_threshold_mm, 1e-6)
    return np.clip(1.0 - p / denom, 0.0, 1.0)


def desiccation_favorability(
    cwd_norm: NDArray[np.float64],
    dryness: NDArray[np.float64],
    precip_deficit: NDArray[np.float64],
    *,
    w_cwd: float, w_dryness: float, w_precip_deficit: float,
) -> NDArray[np.float64]:
    """Weighted composite of three dryness drivers, clipped to ``[0, 1]``."""
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)
    w_sum = max(w_cwd + w_dryness + w_precip_deficit, 1e-10)
    z = (
        w_cwd / w_sum * safe(cwd_norm)
        + w_dryness / w_sum * safe(dryness)
        + w_precip_deficit / w_sum * safe(precip_deficit)
    )
    return np.clip(z, 0.0, 1.0)


# ===========================================================================
# Section 8 — Chronic drought functional (foundation delegate)
# ===========================================================================


def chronic_drought_functional(
    daily_intensity: NDArray[np.float64], *, kappa: float,
) -> NDArray[np.float64]:
    """``D_drought(t) = cumsum(intensity^kappa)`` via foundation.

    Negative inputs are pre-clipped to 0 so the fractional exponent
    stays real-valued.
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(daily_intensity, dtype=np.float64), nan=0.0),
        0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ===========================================================================
# Section 9 — Local climatology + anomaly + percentile rank
# ===========================================================================
#
# Same pattern as the other Phase-3 hazards: a per-cell, per-month
# climatology block that stays local until foundation Climatology can
# consume derived series.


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




def empirical_percentile_rank(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.climatology.kernels.empirical_percentile_rank_100`."""
    return _climatology_kernels.empirical_percentile_rank_100(values)




# ===========================================================================
# Section 10 — Normalization
# ===========================================================================


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Domain-wide min-max normalization to [0, 1].

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`.
    """
    return _numerics_kernels.min_max_normalize(x)


def spei_to_unit_interval(
    spei_value: NDArray[np.float64],
    *,
    scale: float = 1.0,
) -> NDArray[np.float64]:
    """Map a (signed) SPEI series onto ``[0, 1]`` via a logistic.

    ``unit = sigmoid(scale * SPEI)``. Drier-than-normal SPEI (>0) maps
    above 0.5; wetter (<0) maps below 0.5.
    """
    return sigmoid(scale * np.asarray(spei_value, dtype=np.float64))


# ===========================================================================
# Section 11 — Composite hazard index
# ===========================================================================


def drought_hazard_index(
    cwd_medium_n: NDArray[np.float64],
    spei_long_n: NDArray[np.float64],
    dryness_persistence_n: NDArray[np.float64],
    chronic_n: NDArray[np.float64],
    shrink_swell_exposure_n: NDArray[np.float64],
    *,
    w_cwd_medium: float,
    w_spei_long: float,
    w_dryness_persistence: float,
    w_chronic: float,
    w_shrink_swell: float,
    scale: float,
    center: float,
) -> NDArray[np.float64]:
    """Composite drought hazard index in ``[0, 1]``.

    ``H = sigmoid(scale * (z - center))`` where ``z`` is a weighted sum of
    the five normalized components. Weights are renormalized to sum to 1.
    """
    def safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    weights = np.array([
        w_cwd_medium, w_spei_long, w_dryness_persistence,
        w_chronic, w_shrink_swell,
    ], dtype=np.float64)
    w_sum = max(float(np.sum(weights)), 1e-10)
    w = weights / w_sum
    z = (
        w[0] * safe(cwd_medium_n)
        + w[1] * safe(spei_long_n)
        + w[2] * safe(dryness_persistence_n)
        + w[3] * safe(chronic_n)
        + w[4] * safe(shrink_swell_exposure_n)
    )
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


def spei_panel(
    deficit_window: NDArray[np.float64],
    months: NDArray[np.int32],
    *,
    min_obs_for_std: int = 2,
    clip_min: float = -5.0,
    clip_max: float = 5.0,
) -> NDArray[np.float64]:
    """Panel form of :func:`spei`, row-for-row identical.

    ``monthly_mean`` / ``monthly_std`` are the dict-keyed reductions the
    series version uses; their panel counterparts in
    :mod:`foundation.climatology.kernels` reduce per row for bit-exact
    agreement, and carry the same defaults (mean 0.0 for an empty month,
    std 1.0 when undersampled). Everything after them is elementwise, so
    the whole function is exact.
    """
    arr = np.atleast_2d(np.asarray(deficit_window, dtype=np.float64))
    clim_mean = _climatology_kernels.monthly_climatology_panel(arr, months)
    clim_std = _climatology_kernels.monthly_climatology_std_panel(
        arr, months, min_obs=min_obs_for_std,
    )
    mu = _climatology_kernels.monthly_climatology_series_panel(clim_mean, months)
    sigma = np.maximum(
        _climatology_kernels.monthly_climatology_series_panel(clim_std, months),
        1e-6,
    )
    out = -(arr - mu) / sigma
    return np.clip(out, clip_min, clip_max)
