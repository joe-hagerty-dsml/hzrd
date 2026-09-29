"""Pure numpy kernels for the Line Slap Support Model.

After the foundation-first refactor (Phase 3c), env-physics primitives
that overlap with Level 1 / Level 2 foundation engines are thin wrappers
around the canonical implementations:

- ``rolling_mean``                  -> ``foundation.temporal.rolling.rolling_mean``
- ``rolling_max``                   -> ``foundation.temporal.rolling.rolling_max``
- ``rolling_sum``                   -> ``foundation.temporal.rolling.rolling_sum``
- ``rolling_exceedance_count``      -> ``foundation.temporal.rolling.rolling_exceedance_count``
- ``chronic_line_slap_functional``  -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``

Line-slap-specific physics — the probability / intensity sigmoid pair, the
state combiner (ice + snow), the cell-local monthly climatology + anomaly,
the composite support index, the forecast-mode ensemble exceedance +
antecedent-load propagator — stays here.

Every public name continues to follow the Section 5H spec.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hazard_platform.foundation.climatology import kernels as _climatology_kernels
from hazard_platform.foundation.numerics import kernels as _numerics_kernels
from hazard_platform.foundation.temporal import rolling as _temporal_rolling

# ═══════════════════════════════════════════════════════════════════════════
# Section 9 — Probability and intensity
# ═══════════════════════════════════════════════════════════════════════════


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid, clipped to +-500.

    Wrapper around :func:`foundation.numerics.kernels.logistic`. This hazard
    shipped with the simple form, which is NOT bitwise equal to the two-branch
    ``logistic_stable`` the other six use, so the delegation target is not
    interchangeable.
    """
    return _numerics_kernels.logistic(z)


def line_slap_probability(
    ls_base: NDArray[np.float64], scale: float = 6.0, center: float = 0.5,
) -> NDArray[np.float64]:
    """``LS_prob(x,t) = σ(scale * (LS_base - center))``."""
    return sigmoid(scale * (ls_base - center))


def line_slap_intensity(
    ls_prob: NDArray[np.float64], load_norm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``LS_int(x,t) = LS_prob * h_load``."""
    return np.clip(ls_prob * load_norm, 0.0, 1.0)


def combine_states(
    ice: NDArray[np.float64], snow: NDArray[np.float64],
    ice_weight: float = 0.5, snow_weight: float = 0.5,
) -> NDArray[np.float64]:
    """Weighted sum of ice and snow state, NaN-safe, non-negative."""
    ice_safe = np.where(np.isnan(ice), 0.0, ice)
    snow_safe = np.where(np.isnan(snow), 0.0, snow)
    total = ice_weight + snow_weight
    if total < 1e-10:
        return np.zeros_like(ice_safe)
    return np.maximum((ice_weight * ice_safe + snow_weight * snow_safe) / total, 0.0)


def normalize_load_min_max(load: NDArray[np.float64]) -> NDArray[np.float64]:
    """Min-max normalize a combined-state array."""
    valid = load[~np.isnan(load)]
    if len(valid) == 0:
        return np.full_like(load, np.nan)
    lo, hi = float(np.min(valid)), float(np.max(valid))
    denom = hi - lo
    if denom < 1e-10:
        return np.where(np.isnan(load), np.nan, 0.5)
    return np.clip((load - lo) / denom, 0.0, 1.0)


def normalize_load_saturation(
    load: NDArray[np.float64], saturation: float,
) -> NDArray[np.float64]:
    """Saturation-based normalization."""
    if saturation <= 0.0:
        raise ValueError("saturation must be positive")
    return np.clip(np.maximum(load, 0.0) / saturation, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════
# Section 10 — Temporal operators (delegate to foundation.temporal.rolling)
# ═══════════════════════════════════════════════════════════════════════════


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_mean`."""
    return _temporal_rolling.rolling_mean(np.asarray(x, dtype=np.float64), window=window)


def rolling_max(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_max`."""
    return _temporal_rolling.rolling_max(np.asarray(x, dtype=np.float64), window=window)


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_sum`."""
    return _temporal_rolling.rolling_sum(np.asarray(x, dtype=np.float64), window=window)


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Wrapper around :func:`foundation.temporal.rolling.rolling_exceedance_count`.

    ``E_ls,k(x,t) = Σ 1[LS_prob(x,t-i) > τ_ls]``
    """
    return _temporal_rolling.rolling_exceedance_count(
        np.asarray(x, dtype=np.float64), window=window, threshold=threshold,
    )


def cumulative_line_slap_opportunity(
    ls_int: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """``LS_cum,k(x,t) = Σ LS_int(x,t-i)``.

    Accumulated over PARTIAL windows during spin-up. The 7-day total feeds
    the composite support index, and a plain trailing window is NaN for its
    first ``window - 1`` samples - which the composite reads as zero
    opportunity, stepping the index on the day the window fills.
    """
    return _temporal_rolling.rolling_sum_partial(
        np.asarray(ls_int, dtype=np.float64), window=window,
    )


def persistence_favorable(
    ls_prob: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Persistence of line-slap-favorable conditions.

    Counted over PARTIAL windows during spin-up, as with
    :func:`cumulative_line_slap_opportunity`.
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        np.asarray(ls_prob, dtype=np.float64),
        window=window, threshold=threshold,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Section 11 — Climatology and anomaly
# ═══════════════════════════════════════════════════════════════════════════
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




# ═══════════════════════════════════════════════════════════════════════════
# Section 13 — Chronic dynamic-release functional
# ═══════════════════════════════════════════════════════════════════════════


def chronic_line_slap_functional(
    ls_int: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_ls(x,t) = cumsum(LS_int(x,t)^κ)``.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative values are clipped to 0 (matching the
    previous in-package contract).
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(ls_int, dtype=np.float64), nan=0.0), 0.0,
    )
    return _temporal_rolling.rolling_cumulative_exposure(arr, exponent=kappa)


# ═══════════════════════════════════════════════════════════════════════════
# Section 14 — Final hazard / support index
# ═══════════════════════════════════════════════════════════════════════════


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Domain-wide min-max normalization to [0, 1].

    Wrapper around :func:`foundation.numerics.kernels.min_max_normalize`.
    """
    return _numerics_kernels.min_max_normalize(x)


def line_slap_hazard_index(
    prob_n: NDArray[np.float64],
    int_n: NDArray[np.float64],
    cum_n: NDArray[np.float64],
    chronic_n: NDArray[np.float64],
    anom_n: NDArray[np.float64],
    b1: float = 0.30, b2: float = 0.25, b3: float = 0.20,
    b4: float = 0.10, b5: float = 0.15,
    scale: float = 6.0, center: float = 0.5,
) -> NDArray[np.float64]:
    """Final line slap support index (Section 14).

    ``H = σ(scale * (z - center))`` with
    ``z = b1*prob + b2*int + b3*cum + b4*chronic + b5*anom``.
    Weights are renormalized to sum to 1.
    """
    def _safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    w = np.array([b1, b2, b3, b4, b5], dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-10)
    z = (w[0] * _safe(prob_n) + w[1] * _safe(int_n)
         + w[2] * _safe(cum_n) + w[3] * _safe(chronic_n)
         + w[4] * _safe(anom_n))
    return sigmoid(scale * (z - center))


# ═══════════════════════════════════════════════════════════════════════════
# Section 15 — Forecast helpers
# ═══════════════════════════════════════════════════════════════════════════


def ensemble_exceedance_probability(
    member_values: NDArray[np.float64], threshold: float,
) -> float:
    """``P(H > h*) = (1/M) Σ 1[H_m > h*]``."""
    vals = member_values[~np.isnan(member_values)]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals > threshold))


def propagate_antecedent_load(
    initial_load: float, n_days: int, decay_per_day: float = 0.10,
) -> NDArray[np.float64]:
    """Exponential decay ``L(t+k) = L(t) * (1 - decay)**k``."""
    k = np.arange(n_days, dtype=np.float64)
    return max(float(initial_load), 0.0) * np.power(1.0 - decay_per_day, k)
