"""Pure numpy kernels for the Snow Shedding Support Model.

After the foundation-first refactor (Phase 3b), env-physics primitives that
overlap with Level 1 / Level 2 foundation engines are thin wrappers around
the canonical implementations:

- ``rolling_mean``                  -> ``foundation.temporal.rolling.rolling_mean``
- ``rolling_max``                   -> ``foundation.temporal.rolling.rolling_max``
- ``rolling_sum``                   -> ``foundation.temporal.rolling.rolling_sum``
- ``rolling_exceedance_count``      -> ``foundation.temporal.rolling.rolling_exceedance_count``
- ``chronic_shedding_functional``   -> ``foundation.temporal.rolling.rolling_cumulative_exposure(exponent=kappa)``

Snow-shedding-specific physics — the probability / intensity sigmoid pair,
the cell-local monthly climatology + anomaly, the composite support index,
the forecast-mode ensemble exceedance + antecedent-load propagator — stays
here. The monthly climatology block stays local because the foundation
Climatology engine is currently silver-observation-only; it cannot yet
accept arbitrary derived series like ``shedding_baseline``.

Every public name continues to follow the Section 5F spec.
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


def load_presence_gate(
    antecedent_load_kg_m2: NDArray[np.float64],
    *,
    presence_load_kg_m2: float,
) -> NDArray[np.float64]:
    """Whether the conductor carries a load to shed at all, in ``[0, 1]``.

    ``G = clip(L / L_presence, 0, 1)``

    A PRESENCE indicator, not a magnitude: it saturates at a load small
    enough to be sheddable, so every genuinely loaded day reads 1.0 and
    only the empty ones are damped. Magnitude belongs to
    :func:`shedding_intensity`, which multiplies by the load normalised
    against ``load_saturation_kg_m2``; using magnitude here too would
    count it twice.
    """
    if presence_load_kg_m2 <= 0.0:
        raise ValueError("presence_load_kg_m2 must be positive")
    load = np.maximum(
        np.nan_to_num(np.asarray(antecedent_load_kg_m2, dtype=np.float64)), 0.0,
    )
    return np.clip(load / presence_load_kg_m2, 0.0, 1.0)


def shedding_probability(
    shed_base: NDArray[np.float64],
    load_presence: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Shedding probability support (Section 9), GATED on the load.

    ``Shed_prob(x,t) = G_presence(x,t) * Shed_base(x,t)``

    YOU CANNOT SHED A LOAD YOU DO NOT HAVE. An antecedent load is a
    NECESSARY condition for a release, and only one of the five terms
    behind ``Shed_base`` knows whether any snow is present
    (``load_instability``, weight 0.20). The other 0.80 - the temperature,
    radiation and wind triggers and the retention loss - describe weather
    that WOULD release a load if one existed, and all of them peak in warm
    sunny conditions, which is exactly when there is nothing on the line.

    MEASURED on the conformance fixture, a warm snow-free spell outranked
    a thaw following a loading storm::

        quantity                      load_then_thaw  no_load_thaw  ratio
        load_instability                     0.1166        0.0993   1.175
        retention_loss                       0.1689        0.2512   0.673
        shedding_baseline                    0.2044        0.2542   0.804
        shedding_probability                 0.1489        0.1904   0.782

    ``load_instability`` was the ONLY term that ordered the two regimes
    correctly, and at 0.20 it could not outvote the rest.

    NO SIGMOID. This was ``σ(scale * (Shed_base - center))`` with
    ``center=0.5``, and ``Shed_base`` was itself a squashed weighted mean,
    so the chain had a FLOOR: with every trigger and the load at exactly
    zero it returned ``σ(5*(0-0.5)) = 0.0759`` and then
    ``σ(6*(0.0759-0.5)) = 0.0728`` - a 7.3 % chance of snow coming off a
    conductor carrying no snow. Both squashes are gone, for the reason
    eec7f5b removed three others: a weighted mean of quantities already
    clipped to ``[0, 1]`` is bounded by construction, so the sigmoid
    bounded nothing and only cost the zero.
    """
    base = np.clip(
        np.nan_to_num(np.asarray(shed_base, dtype=np.float64)), 0.0, 1.0,
    )
    gate = np.clip(
        np.nan_to_num(np.asarray(load_presence, dtype=np.float64)), 0.0, 1.0,
    )
    return np.clip(gate * base, 0.0, 1.0)


def shedding_intensity(
    shed_prob: NDArray[np.float64],
    load_norm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Shedding intensity support (Section 9).

    ``Shed_int(x,t) = Shed_prob(x,t) * L_snow_norm(x,t)``
    """
    return np.clip(shed_prob * load_norm, 0.0, 1.0)


def normalize_load_min_max(load: NDArray[np.float64]) -> NDArray[np.float64]:
    """Min–max normalization of a snow-load array. NaNs preserved."""
    valid = load[~np.isnan(load)]
    if len(valid) == 0:
        return np.full_like(load, np.nan)
    lo, hi = float(np.min(valid)), float(np.max(valid))
    denom = hi - lo
    if denom < 1e-10:
        return np.where(np.isnan(load), np.nan, 0.5)
    return np.clip((load - lo) / denom, 0.0, 1.0)


def normalize_load_saturation(
    load: NDArray[np.float64], saturation_kg_m2: float,
) -> NDArray[np.float64]:
    """Saturation-based normalization: ``L/sat`` clipped to [0,1]."""
    if saturation_kg_m2 <= 0.0:
        raise ValueError("saturation_kg_m2 must be positive")
    return np.clip(np.maximum(load, 0.0) / saturation_kg_m2, 0.0, 1.0)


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

    ``E_shed,k(x,t) = Σ 1[Shed_prob(x,t-i) > τ_shed]``
    """
    return _temporal_rolling.rolling_exceedance_count(
        np.asarray(x, dtype=np.float64), window=window, threshold=threshold,
    )


def cumulative_shedding_opportunity(
    shed_int: NDArray[np.float64], window: int,
) -> NDArray[np.float64]:
    """``Shed_cum,k(x,t) = Σ Shed_int(x,t-i)`` over ``k`` days (Section 10).

    Accumulated over PARTIAL windows during spin-up. The 7-day total feeds
    the composite support index, and a plain trailing window is NaN for its
    first ``window - 1`` samples - which the composite reads as zero
    opportunity, stepping the index on the day the window fills.
    """
    return _temporal_rolling.rolling_sum_partial(
        np.asarray(shed_int, dtype=np.float64), window=window,
    )


def persistence_favorable(
    shed_prob: NDArray[np.float64], window: int, threshold: float,
) -> NDArray[np.float64]:
    """Persistence of shedding-favorable conditions (Section 10).

    Count of days in the trailing window whose probability exceeds
    ``threshold``, over PARTIAL windows during spin-up (see
    :func:`cumulative_shedding_opportunity`).
    """
    return _temporal_rolling.rolling_exceedance_count_partial(
        np.asarray(shed_prob, dtype=np.float64),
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
# Section 13 — Chronic release functional
# ═══════════════════════════════════════════════════════════════════════════


def chronic_shedding_functional(
    shed_int: NDArray[np.float64], kappa: float = 1.5,
) -> NDArray[np.float64]:
    """``D_shed(x,t) = cumsum(Shed_int(x,t)^κ)`` with NaN-safe cumsum.

    Thin wrapper around
    :func:`foundation.temporal.rolling.rolling_cumulative_exposure` with
    ``exponent=kappa``. Negative values of ``shed_int`` are clipped to 0
    (matching the previous in-package contract).
    """
    arr = np.maximum(
        np.nan_to_num(np.asarray(shed_int, dtype=np.float64), nan=0.0), 0.0,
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


def shedding_hazard_index(
    prob_n: NDArray[np.float64],
    int_n: NDArray[np.float64],
    cum_n: NDArray[np.float64],
    chronic_n: NDArray[np.float64],
    anom_n: NDArray[np.float64],
    b1: float = 0.55, b2: float = 0.25, b3: float = 0.20,
    b4: float = 0.0, b5: float = 0.0,
) -> NDArray[np.float64]:
    """Final snow shedding support index (Section 14).

    ``H = b1*prob_n + b2*int_n + b3*cum_n + b4*chronic_n + b5*anom_n``

    Weights are renormalized internally so they sum to 1.

    NO LOGISTIC SQUASH. This ended in ``sigma(scale * (z - center))`` with
    ``center=0.5``, so a cell with EVERY term exactly zero read
    ``σ(6*(0-0.5)) = 0.0474``. Removed for the reason eec7f5b removed it
    from three other indices: ``z`` is a weighted mean of quantities
    already clipped to ``[0, 1]`` divided by weights summing to 1, so it
    is bounded by construction and the squash bounded nothing. It also
    destroyed the dynamic range - these terms span a few hundredths on
    real forcing while ``center`` sat at 0.5, so the sigmoid operated
    entirely in its flat lower tail.

    ``b4`` and ``b5`` default to ZERO; see
    ``config.HazardIndexConfig`` for why the chronic and anomaly terms
    cannot carry weight. Their 0.25 moved to ``b1``, keeping the sum at
    1.0.
    """
    def _safe(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(np.isnan(a), 0.0, a)

    weights = np.array([b1, b2, b3, b4, b5], dtype=np.float64)
    w_sum = max(float(np.sum(weights)), 1e-10)
    w = weights / w_sum

    z = (
        w[0] * _safe(prob_n) + w[1] * _safe(int_n) + w[2] * _safe(cum_n)
        + w[3] * _safe(chronic_n) + w[4] * _safe(anom_n)
    )
    return np.clip(z, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════
# Section 15 — Forecast propagation helpers
# ═══════════════════════════════════════════════════════════════════════════


def ensemble_exceedance_probability(
    member_values: NDArray[np.float64], threshold: float,
) -> float:
    """``P(H > h*) = (1/M) Σ 1[H_m > h*]`` across a 1-D ensemble slice."""
    vals = member_values[~np.isnan(member_values)]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals > threshold))


def propagate_antecedent_load(
    initial_load: float, n_days: int, decay_per_day: float = 0.10,
) -> NDArray[np.float64]:
    """Exponential-decay load propagation used by the short-term forecast.

    When no fresh snow is assumed during the forecast window,
    ``L(t+k) = L(t) * (1 - decay_per_day) ** k``.
    """
    k = np.arange(n_days, dtype=np.float64)
    return max(float(initial_load), 0.0) * np.power(1.0 - decay_per_day, k)
