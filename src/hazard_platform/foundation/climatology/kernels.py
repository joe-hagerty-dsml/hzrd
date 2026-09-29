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


# ---------------------------------------------------------------------------
# Derived-series API: dict-keyed monthly climatology + anomaly + percentile
# ---------------------------------------------------------------------------
#
# The functions below operate on the same math as the array-keyed canonicals
# above but return per-month *dicts* with explicit defaults for missing
# months. They are designed for hazard models that compute a per-cell
# monthly climatology of an arbitrary derived series (e.g.,
# ``shedding_baseline``, ``cwd_mm``) and need a graceful fallback when a
# given month has no observations.
#
# The hazard-side legacy contract was:
# - empty month -> 0.0 mean, 1.0 std
# - ddof=0 by default (population std)
# - empirical percentile in [0, 100], "right" insertion convention
#
# These functions encode that contract via keyword arguments so the
# foundation engine remains the single source of truth.


def monthly_climatology_dict(
    values: np.ndarray,
    months: np.ndarray,
    *,
    default: float = 0.0,
) -> dict[int, float]:
    """Per-month mean as a dict keyed by month (1-12).

    Missing months map to ``default`` (legacy hazard convention: 0.0).
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    out: dict[int, float] = {}
    for month in range(1, 13):
        mask = (m == month) & ~np.isnan(v)
        out[month] = float(v[mask].mean()) if np.any(mask) else float(default)
    return out


def monthly_climatology_std_dict(
    values: np.ndarray,
    months: np.ndarray,
    *,
    min_obs: int = 2,
    default: float = 1.0,
    ddof: int = 0,
) -> dict[int, float]:
    """Per-month standard deviation as a dict keyed by month (1-12).

    Months with fewer than ``min_obs`` valid samples map to ``default``
    (legacy hazard convention: 1.0). ``ddof`` defaults to 0 (population
    std) to match the legacy in-hazard implementations; pass ``ddof=1``
    for the foundation sample-std convention.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    out: dict[int, float] = {}
    for month in range(1, 13):
        mask = (m == month) & ~np.isnan(v)
        if int(np.sum(mask)) >= min_obs:
            out[month] = float(v[mask].std(ddof=ddof))
        else:
            out[month] = float(default)
    return out


def anomaly_from_dict(
    values: np.ndarray,
    months: np.ndarray,
    climatology_mean: dict[int, float],
    *,
    default_mean: float = 0.0,
) -> np.ndarray:
    """Anomaly vs a dict-keyed monthly climatological mean.

    ``A(t) = X(t) - climatology_mean[month(t)]``. NaN inputs are
    preserved as NaN. Missing months fall back to ``default_mean``.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    out = np.full(v.shape, np.nan)
    valid_idx = np.where(~np.isnan(v))[0]
    for i in valid_idx:
        out[i] = v[i] - climatology_mean.get(int(m[i]), default_mean)
    return out


def normalized_anomaly_from_dict(
    anomaly_values: np.ndarray,
    months: np.ndarray,
    climatology_std: dict[int, float],
    *,
    default_std: float = 1.0,
    sigma_floor: float = 1e-6,
) -> np.ndarray:
    """Z-score-style anomaly from a dict-keyed std.

    ``Z(t) = A(t) / max(climatology_std[month(t)], sigma_floor)``.
    NaN inputs are preserved as NaN.
    """
    a = np.asarray(anomaly_values, dtype=np.float64)
    m = np.asarray(months, dtype=np.int64)
    out = np.full(a.shape, np.nan)
    valid_idx = np.where(~np.isnan(a))[0]
    for i in valid_idx:
        sigma = max(climatology_std.get(int(m[i]), default_std), sigma_floor)
        out[i] = a[i] / sigma
    return out


def empirical_percentile_rank_100(values: np.ndarray) -> np.ndarray:
    """Empirical percentile rank in ``[0, 100]`` (NaN preserved).

    Uses "right"-side insertion (rank counts strict-less-than ties on the
    left), matching the legacy hazard convention. Use
    :func:`empirical_percentile` for the [0, 1] foundation convention.
    """
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    valid_mask = ~np.isnan(v)
    valid = v[valid_mask]
    if len(valid) == 0:
        return out
    sorted_vals = np.sort(valid)
    ranks = np.searchsorted(sorted_vals, valid, side="right") / len(sorted_vals) * 100.0
    out[valid_mask] = ranks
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


# ---------------------------------------------------------------------------
# Panel API: the dict-keyed derived-series kernels, vectorized across cells
# ---------------------------------------------------------------------------
#
# The dict-keyed functions above are per-cell: a hazard pipeline calling
# them once per grid cell pays Python-loop overhead proportional to the
# cell count. The functions below compute exactly the same quantities for
# a whole panel of cells at once.
#
# Panel convention (shared with ``foundation.temporal.rolling``): values
# have shape ``(n_cells, n_steps)`` with **time on the last axis**, and
# every cell in a panel shares the same ``months`` vector of length
# ``n_steps``. Row ``i`` of every output equals the dict-keyed result for
# row ``i`` of the input; that equivalence is pinned by tests.


def monthly_climatology_panel(
    values: np.ndarray,
    months: np.ndarray,
    *,
    default: float = 0.0,
) -> np.ndarray:
    """Per-cell, per-month mean as a ``(n_cells, 12)`` table.

    Column ``m - 1`` holds the mean for month ``m``. Months with no valid
    samples for a given cell hold ``default``, matching
    :func:`monthly_climatology_dict`.

    **Bit-exact with the dict API by construction.** Each cell-month mean
    is a 1-D ``ndarray.mean()`` over exactly the values the dict version
    would have reduced, in the same order. A fully vectorized
    ``block.mean(axis=1)`` would be ~30x faster but is *not*
    bit-identical: NumPy's pairwise summation blocks differently for a
    2-D axis reduction than for a 1-D one, and the resulting ~1 ULP
    difference tips ``round(x, 2)`` on a couple of percent of rows. The
    month slicing and NaN bookkeeping around the reduction are still
    vectorized, so only the reductions themselves cost Python calls.
    """
    v = np.atleast_2d(np.asarray(values, dtype=np.float64))
    m = np.asarray(months, dtype=np.int64)
    if v.shape[-1] != m.shape[-1]:
        raise ValueError(
            f"values last axis {v.shape[-1]} != months length {m.shape[-1]}"
        )
    n_cells = v.shape[0]
    out = np.full((n_cells, 12), float(default), dtype=np.float64)
    for month in range(1, 13):
        cols = np.flatnonzero(m == month)
        if cols.size == 0:
            continue
        # Contiguous per-row slices, so row.mean() reduces the same
        # buffer layout the dict version's v[mask] produced.
        block = np.ascontiguousarray(v[:, cols])
        nan = np.isnan(block)
        has_nan = nan.any(axis=1)
        column = out[:, month - 1]
        for i in np.flatnonzero(~has_nan):
            column[i] = block[i].mean()
        for i in np.flatnonzero(has_nan):
            row = block[i][~nan[i]]
            if row.size:
                column[i] = row.mean()
        out[:, month - 1] = column
    return out


def monthly_climatology_series_panel(
    climatology: np.ndarray,
    months: np.ndarray,
) -> np.ndarray:
    """Broadcast a ``(n_cells, 12)`` climatology back onto the time axis.

    Returns ``(n_cells, n_steps)`` where each column carries the cell's
    climatological mean for that step's month.
    """
    clim = np.atleast_2d(np.asarray(climatology, dtype=np.float64))
    m = np.asarray(months, dtype=np.int64)
    return clim[:, m - 1]


def anomaly_from_panel(
    values: np.ndarray,
    months: np.ndarray,
    climatology: np.ndarray,
) -> np.ndarray:
    """``A(t) = X(t) - climatology[month(t)]`` for a whole panel.

    NaN inputs stay NaN. ``climatology`` is the ``(n_cells, 12)`` table
    from :func:`monthly_climatology_panel`, whose missing-month default
    already encodes the dict API's fallback.
    """
    v = np.atleast_2d(np.asarray(values, dtype=np.float64))
    return v - monthly_climatology_series_panel(climatology, months)


def empirical_percentile_rank_100_panel(values: np.ndarray) -> np.ndarray:
    """Row-wise empirical percentile rank in ``[0, 100]`` (NaN preserved).

    Matches :func:`empirical_percentile_rank_100` per row, including its
    "right"-side tie convention: tied values all take the rank of the
    last member of their tie run, and the denominator is the count of
    valid (non-NaN) samples in that row.

    Fully vectorized. NumPy sorts NaN to the end of each row, so the
    tie-run scan below never has to special-case them; the NaN positions
    are masked back out at the end.
    """
    v = np.atleast_2d(np.asarray(values, dtype=np.float64))
    n_steps = v.shape[-1]
    out = np.full(v.shape, np.nan, dtype=np.float64)
    if n_steps == 0:
        return out

    valid = ~np.isnan(v)
    n_valid = valid.sum(axis=-1)

    order = np.argsort(v, axis=-1, kind="stable")
    sorted_v = np.take_along_axis(v, order, axis=-1)

    # Mark the last element of every tie run. NaN != NaN is True, so each
    # trailing NaN forms its own run and cannot merge with real values.
    is_run_end = np.empty(sorted_v.shape, dtype=bool)
    is_run_end[..., -1] = True
    if n_steps > 1:
        is_run_end[..., :-1] = sorted_v[..., :-1] != sorted_v[..., 1:]

    # For each sorted position, the index of its run's last element is the
    # smallest run-end index at or after it -> reverse running minimum.
    idx = np.arange(n_steps, dtype=np.int64)
    bounds = np.where(is_run_end, idx, n_steps)
    run_end = np.minimum.accumulate(bounds[..., ::-1], axis=-1)[..., ::-1]

    ranks_sorted = (run_end + 1).astype(np.float64)
    ranks = np.empty_like(ranks_sorted)
    np.put_along_axis(ranks, order, ranks_sorted, axis=-1)

    denom = np.where(n_valid > 0, n_valid, 1)[..., None].astype(np.float64)
    scaled = ranks / denom * 100.0
    np.copyto(out, scaled, where=valid & (n_valid[..., None] > 0))
    return out


def monthly_climatology_std_panel(
    values: np.ndarray,
    months: np.ndarray,
    *,
    min_obs: int = 2,
    default: float = 1.0,
    ddof: int = 0,
) -> np.ndarray:
    """Per-cell, per-month standard deviation as a ``(n_cells, 12)`` table.

    Mirrors :func:`monthly_climatology_std_dict`, including its
    ``min_obs`` rule: a cell-month with too few valid samples holds
    ``default`` (the legacy hazard convention of 1.0) rather than a
    degenerate std. ``ddof`` defaults to 0 for the same reason.

    Bit-exact with the dict API, for the reason given on
    :func:`monthly_climatology_panel`.
    """
    v = np.atleast_2d(np.asarray(values, dtype=np.float64))
    m = np.asarray(months, dtype=np.int64)
    if v.shape[-1] != m.shape[-1]:
        raise ValueError(
            f"values last axis {v.shape[-1]} != months length {m.shape[-1]}"
        )
    n_cells = v.shape[0]
    out = np.full((n_cells, 12), float(default), dtype=np.float64)
    for month in range(1, 13):
        cols = np.flatnonzero(m == month)
        if cols.size == 0:
            continue
        block = np.ascontiguousarray(v[:, cols])
        nan = np.isnan(block)
        counts = (~nan).sum(axis=1)
        has_nan = nan.any(axis=1)
        column = out[:, month - 1]
        for i in np.flatnonzero((counts >= min_obs) & ~has_nan):
            column[i] = block[i].std(ddof=ddof)
        for i in np.flatnonzero((counts >= min_obs) & has_nan):
            column[i] = block[i][~nan[i]].std(ddof=ddof)
        out[:, month - 1] = column
    return out


def normalized_anomaly_from_panel(
    anomaly_values: np.ndarray,
    months: np.ndarray,
    climatology_std: np.ndarray,
    *,
    sigma_floor: float = 1e-6,
) -> np.ndarray:
    """``Z(t) = A(t) / max(std[month(t)], sigma_floor)`` for a whole panel.

    ``climatology_std`` is the ``(n_cells, 12)`` table from
    :func:`monthly_climatology_std_panel`, whose ``min_obs`` default
    already encodes the dict API's missing-month fallback. NaN inputs
    stay NaN.
    """
    a = np.atleast_2d(np.asarray(anomaly_values, dtype=np.float64))
    sigma = monthly_climatology_series_panel(climatology_std, months)
    return a / np.maximum(sigma, sigma_floor)
