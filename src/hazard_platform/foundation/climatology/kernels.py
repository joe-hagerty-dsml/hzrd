"""Pure-numpy kernels for the Climatology / Anomaly / Event engine.

All kernels operate on 1-D numpy arrays (one cell x one variable x time
series unless noted). Aggregations across (cell, variable) keys are the
pipeline's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Northern-hemisphere meteorological seasons.
SEASON_DJF = "DJF"
SEASON_MAM = "MAM"
SEASON_JJA = "JJA"
SEASON_SON = "SON"
SEASONS: tuple[str, ...] = (SEASON_DJF, SEASON_MAM, SEASON_JJA, SEASON_SON)

_MONTH_TO_SEASON = {
    12: SEASON_DJF, 1: SEASON_DJF, 2: SEASON_DJF,
    3: SEASON_MAM, 4: SEASON_MAM, 5: SEASON_MAM,
    6: SEASON_JJA, 7: SEASON_JJA, 8: SEASON_JJA,
    9: SEASON_SON, 10: SEASON_SON, 11: SEASON_SON,
}


def season_from_month(months: np.ndarray) -> np.ndarray:
    """Map integer months (1-12) to a meteorological season string."""
    arr = np.asarray(months)
    out = np.empty(arr.shape, dtype=object)
    for i, m in enumerate(arr):
        out[i] = _MONTH_TO_SEASON.get(int(m), "")
    return out


def monthly_climatology(values: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Per-month mean. Returns a length-12 array indexed by month-1.

    NaNs are ignored; months with no observations return NaN.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    out = np.full(12, np.nan)
    for month_idx in range(12):
        mask = (m == month_idx + 1) & ~np.isnan(v)
        if np.any(mask):
            out[month_idx] = float(v[mask].mean())
    return out


def monthly_climatology_std(values: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Per-month standard deviation. NaN months → NaN."""
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    out = np.full(12, np.nan)
    for month_idx in range(12):
        mask = (m == month_idx + 1) & ~np.isnan(v)
        if np.sum(mask) >= 2:
            out[month_idx] = float(v[mask].std(ddof=1))
        elif np.sum(mask) == 1:
            out[month_idx] = 0.0
    return out


def seasonal_climatology(values: np.ndarray, seasons: np.ndarray) -> dict[str, float]:
    """Per-season mean keyed by season string ('DJF', 'MAM', 'JJA', 'SON')."""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(seasons)
    out: dict[str, float] = {}
    for season in SEASONS:
        mask = (s == season) & ~np.isnan(v)
        out[season] = float(v[mask].mean()) if np.any(mask) else float("nan")
    return out


def seasonal_climatology_std(values: np.ndarray, seasons: np.ndarray) -> dict[str, float]:
    """Per-season standard deviation."""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(seasons)
    out: dict[str, float] = {}
    for season in SEASONS:
        mask = (s == season) & ~np.isnan(v)
        if np.sum(mask) >= 2:
            out[season] = float(v[mask].std(ddof=1))
        elif np.sum(mask) == 1:
            out[season] = 0.0
        else:
            out[season] = float("nan")
    return out


def anomaly(values: np.ndarray, months: np.ndarray, climatology_mean: np.ndarray) -> np.ndarray:
    """A(x,t) = X(x,t) - mu_m(x).

    Args:
        values: Time series of observations.
        months: Same-length integer-month array.
        climatology_mean: Length-12 monthly climatology array.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    return v - climatology_mean[m - 1]


def z_anomaly(
    values: np.ndarray,
    months: np.ndarray,
    climatology_mean: np.ndarray,
    climatology_std: np.ndarray,
    *,
    sigma_floor: float = 1e-6,
) -> np.ndarray:
    """Z(x,t) = (X - mu_m) / max(sigma_m, sigma_floor)."""
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    mu = climatology_mean[m - 1]
    sigma = np.maximum(climatology_std[m - 1], sigma_floor)
    return (v - mu) / sigma


def empirical_percentile(values: np.ndarray) -> np.ndarray:
    """Per-row empirical percentile in [0, 1] using the average rank of ties.

    NaNs are returned as NaN and ignored from the rank.
    """
    v = np.asarray(values, dtype=np.float64)
    n_total = v.size
    out = np.full(n_total, np.nan)
    valid_mask = ~np.isnan(v)
    if not np.any(valid_mask):
        return out
    valid_vals = v[valid_mask]
    n_valid = valid_vals.size
    # Average rank of ties.
    order = valid_vals.argsort()
    ranks = np.empty(n_valid, dtype=np.float64)
    ranks[order] = np.arange(1, n_valid + 1, dtype=np.float64)
    # Apply average-rank-of-ties adjustment.
    sorted_vals = valid_vals[order]
    i = 0
    while i < n_valid:
        j = i
        while j + 1 < n_valid and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            avg = 0.5 * (i + 1 + j + 1)
            ranks[order[i : j + 1]] = avg
        i = j + 1
    out[valid_mask] = ranks / n_valid
    return out


def threshold_exceedance(values: np.ndarray, threshold: float) -> np.ndarray:
    """I_tau(x,t) = 1 if X > tau else 0; NaN inputs map to 0."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros(v.shape, dtype=np.int8)
    out[v > threshold] = 1
    return out


def event_segments(exceedance: np.ndarray, gap_tolerance: int) -> np.ndarray:
    """Segment a 0/1 exceedance series into integer event_ids (-1 = no event).

    Zero runs shorter than ``gap_tolerance`` are bridged into the same event.

    Args:
        exceedance: 0/1 array.
        gap_tolerance: Maximum length of a zero run that should be absorbed
            into the surrounding event.

    Returns:
        Integer array of the same length: -1 for off, 0,1,2,... for events.
    """
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance must be >= 0")
    e = np.asarray(exceedance, dtype=np.int8)
    n = e.size
    if n == 0:
        return np.array([], dtype=np.int64)

    # Bridge short zero runs.
    bridged = e.copy()
    if gap_tolerance > 0:
        i = 0
        while i < n:
            if bridged[i] == 0:
                run_start = i
                while i < n and bridged[i] == 0:
                    i += 1
                run_len = i - run_start
                if (
                    run_start > 0
                    and i < n
                    and run_len <= gap_tolerance
                ):
                    bridged[run_start:i] = 1
            else:
                i += 1

    # Assign event IDs to contiguous 1-runs.
    out = np.full(n, -1, dtype=np.int64)
    event_id = 0
    i = 0
    while i < n:
        if bridged[i] == 1:
            j = i
            while j < n and bridged[j] == 1:
                j += 1
            out[i:j] = event_id
            event_id += 1
            i = j
        else:
            i += 1
    return out


@dataclass(frozen=True)
class EventFeatures:
    """Per-event aggregate metrics returned by :func:`event_features`."""

    event_id: int
    start_idx: int
    end_idx: int  # inclusive
    duration: int
    max_intensity: float
    cumulative_intensity: float
    antecedent_state: float
    recovery_period: int


def event_features(
    values: np.ndarray,
    event_ids: np.ndarray,
    *,
    antecedent_window: int = 7,
    recovery_window: int = 7,
) -> list[EventFeatures]:
    """Compute per-event metrics from a value series and an event-id array.

    Args:
        values: Original value series (NaN-safe).
        event_ids: Output of :func:`event_segments` (same length as ``values``).
        antecedent_window: Number of pre-event days averaged for ``antecedent_state``.
        recovery_window: Number of post-event days inspected for ``recovery_period``;
            the recovery period is the count of post-event days until values fall
            back below the median of the event itself, capped at the window.
    """
    v = np.asarray(values, dtype=np.float64)
    ids = np.asarray(event_ids, dtype=np.int64)
    n = v.size
    out: list[EventFeatures] = []
    if n == 0:
        return out
    unique_ids = sorted(int(i) for i in np.unique(ids) if i >= 0)
    for eid in unique_ids:
        idx = np.where(ids == eid)[0]
        start, end = int(idx.min()), int(idx.max())
        event_vals = v[start : end + 1]
        valid = event_vals[~np.isnan(event_vals)]
        max_int = float(valid.max()) if valid.size else float("nan")
        cum_int = float(np.nansum(event_vals))
        ante_lo = max(0, start - antecedent_window)
        ante_vals = v[ante_lo:start]
        antecedent = float(np.nanmean(ante_vals)) if ante_vals.size else float("nan")
        # Recovery: number of post-event days until value <= event median.
        median = float(np.nanmedian(valid)) if valid.size else float("nan")
        recovery = 0
        if not np.isnan(median):
            for k in range(1, recovery_window + 1):
                idx_post = end + k
                if idx_post >= n:
                    break
                recovery = k
                if v[idx_post] <= median:
                    break
        out.append(
            EventFeatures(
                event_id=eid,
                start_idx=start,
                end_idx=end,
                duration=end - start + 1,
                max_intensity=max_int,
                cumulative_intensity=cum_int,
                antecedent_state=antecedent,
                recovery_period=recovery,
            )
        )
    return out


def rolling_exceedance_count(exceedance: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling count of 1s in ``exceedance`` over ``window`` days."""
    if window < 1:
        raise ValueError("window must be >= 1")
    e = np.asarray(exceedance, dtype=np.float64)
    n = e.size
    out = np.zeros(n, dtype=np.int64)
    if n == 0:
        return out
    cumsum = np.concatenate(([0.0], np.cumsum(e)))
    for i in range(n):
        lo = max(0, i + 1 - window)
        out[i] = int(cumsum[i + 1] - cumsum[lo])
    return out


def return_period_proxy(values: np.ndarray, n_years: float) -> np.ndarray:
    """Empirical Weibull-plotting-position return period (years) per row.

    For each value ``X``, RP = (n + 1) / rank, scaled to years using the
    record length ``n_years``. NaNs return NaN.
    """
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    valid = ~np.isnan(v)
    if not np.any(valid):
        return out
    vv = v[valid]
    nv = vv.size
    # Descending rank: largest = rank 1.
    desc_order = np.argsort(-vv, kind="mergesort")
    ranks = np.empty(nv, dtype=np.float64)
    ranks[desc_order] = np.arange(1, nv + 1)
    rp_in_record = (nv + 1.0) / ranks
    # Scale: record represents n_years; convert "1 in m records" to years.
    out[valid] = rp_in_record * (n_years / max(nv, 1))
    return out
