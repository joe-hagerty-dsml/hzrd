"""Pure numpy kernels for the Line Slap Support Model.

Every kernel maps directly to one equation from Section 5H.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# ═══════════════════════════════════════════════════════════════════════════
# Section 9 — Probability and intensity
# ═══════════════════════════════════════════════════════════════════════════


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """``σ(z) = 1 / (1 + exp(-z))`` with overflow guards."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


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
# Section 10 — Temporal operators
# ═══════════════════════════════════════════════════════════════════════════


def rolling_mean(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Rolling mean. First (window-1) entries NaN."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        vals = x[i - window + 1: i + 1]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            out[i] = float(np.mean(valid))
    return out


def rolling_max(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Rolling max (NaN-tolerant)."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        vals = x[i - window + 1: i + 1]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            out[i] = float(np.max(valid))
    return out


def rolling_sum(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Rolling sum (NaN-tolerant)."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        vals = x[i - window + 1: i + 1]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            out[i] = float(np.sum(valid))
    return out


def rolling_exceedance_count(
    x: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """``E_ls,k(x,t) = Σ 1[LS_prob(x,t-i) > τ_ls]``."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        vals = x[i - window + 1: i + 1]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            out[i] = float(np.sum(valid > threshold))
    return out


def cumulative_line_slap_opportunity(
    ls_int: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """``LS_cum,k(x,t) = Σ LS_int(x,t-i)``."""
    return rolling_sum(ls_int, window)


def persistence_favorable(
    ls_prob: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Persistence of line-slap-favorable conditions."""
    return rolling_exceedance_count(ls_prob, window, threshold)


# ═══════════════════════════════════════════════════════════════════════════
# Section 11 — Climatology and anomaly
# ═══════════════════════════════════════════════════════════════════════════


def monthly_climatology(
    values: NDArray[np.float64], months: NDArray[np.int32],
) -> dict[int, float]:
    """Monthly climatological mean."""
    clim: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(values)
        clim[m] = float(np.mean(values[mask])) if np.any(mask) else 0.0
    return clim


def monthly_climatology_std(
    values: NDArray[np.float64], months: NDArray[np.int32], min_obs: int = 2,
) -> dict[int, float]:
    """Monthly climatological std (defaults to 1.0 when insufficient obs)."""
    std: dict[int, float] = {}
    for m in range(1, 13):
        mask = (months == m) & ~np.isnan(values)
        std[m] = float(np.std(values[mask])) if int(np.sum(mask)) >= min_obs else 1.0
    return std


def anomaly(
    values: NDArray[np.float64], months: NDArray[np.int32],
    clim_mean: dict[int, float],
) -> NDArray[np.float64]:
    """Anomaly vs monthly climatological mean."""
    out = np.full_like(values, np.nan)
    for i in range(len(values)):
        if not np.isnan(values[i]):
            out[i] = values[i] - clim_mean.get(int(months[i]), 0.0)
    return out


def normalized_anomaly(
    a: NDArray[np.float64], months: NDArray[np.int32],
    clim_std: dict[int, float],
) -> NDArray[np.float64]:
    """Anomaly / max(std, 1e-6)."""
    out = np.full_like(a, np.nan)
    for i in range(len(a)):
        if not np.isnan(a[i]):
            out[i] = a[i] / max(clim_std.get(int(months[i]), 1.0), 1e-6)
    return out


def empirical_percentile_rank(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Percentile rank [0,100] across valid values."""
    out = np.full_like(values, np.nan)
    valid_mask = ~np.isnan(values)
    valid = values[valid_mask]
    if len(valid) == 0:
        return out
    sorted_vals = np.sort(valid)
    ranks = np.searchsorted(sorted_vals, valid, side="right") / len(sorted_vals) * 100.0
    out[valid_mask] = ranks
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Section 13 — Chronic dynamic-release functional
# ═══════════════════════════════════════════════════════════════════════════


def chronic_line_slap_functional(
    ls_int: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_ls(x,t) = cumsum(LS_int(x,t)^κ)``."""
    powered = np.power(np.maximum(np.nan_to_num(ls_int, nan=0.0), 0.0), kappa)
    return np.cumsum(powered)


# ═══════════════════════════════════════════════════════════════════════════
# Section 14 — Final hazard / support index
# ═══════════════════════════════════════════════════════════════════════════


def min_max_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Global min-max normalization. NaNs preserved; constant → 0.5."""
    valid = x[~np.isnan(x)]
    if len(valid) == 0:
        return np.full_like(x, np.nan)
    lo, hi = float(np.min(valid)), float(np.max(valid))
    denom = hi - lo
    if denom < 1e-10:
        return np.where(np.isnan(x), np.nan, 0.5)
    return (x - lo) / denom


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
