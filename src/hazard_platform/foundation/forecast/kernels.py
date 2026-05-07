"""Pure-numpy kernels for the Forecast Translation engine.

Operates on 1-D and 2-D numpy arrays. All datetime work uses ``np.datetime64``
in nanosecond precision; pandas ``Timestamp``/``DatetimeIndex`` interop is
the pipeline's responsibility.
"""

from __future__ import annotations

import numpy as np

# Bucket labels are part of the public table schema (foundation.forecast_*).
HORIZON_HISTORICAL = "historical"
HORIZON_SHORT_TERM = "short_term"
HORIZON_MEDIUM_TERM = "medium_term"
HORIZON_LONG_TERM = "long_term"


def horizon_bucket_from_hours(
    horizon_hours: np.ndarray,
    *,
    short_term_max_hours: int,
    medium_term_max_hours: int,
) -> np.ndarray:
    """Classify each row's horizon into a bucket string.

    Boundaries are inclusive on the upper edge:
    ``short_term`` if ``h <= short_term_max_hours``,
    ``medium_term`` if ``h <= medium_term_max_hours``,
    ``long_term`` otherwise.

    NaN horizons map to ``"historical"``.
    """
    h = np.asarray(horizon_hours, dtype=np.float64)
    out = np.full(h.shape, HORIZON_HISTORICAL, dtype=object)
    finite = ~np.isnan(h)
    out[finite & (h <= short_term_max_hours)] = HORIZON_SHORT_TERM
    out[finite & (h > short_term_max_hours) & (h <= medium_term_max_hours)] = (
        HORIZON_MEDIUM_TERM
    )
    out[finite & (h > medium_term_max_hours)] = HORIZON_LONG_TERM
    return out


def ensemble_exceedance_probability(
    members: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """P(H > h*) = (1/M) sum_m 1[H_m > h*] across the member axis.

    Args:
        members: 2-D array shape (n_members, n_obs). NaN members are dropped.
        threshold: Scalar threshold value h*.

    Returns:
        1-D array of shape (n_obs,) in [0, 1]; columns with all-NaN return NaN.
    """
    arr = np.asarray(members, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("members must be a 2-D (n_members, n_obs) array")
    n_obs = arr.shape[1]
    out = np.full(n_obs, np.nan)
    valid_count = np.sum(~np.isnan(arr), axis=0)
    has_data = valid_count > 0
    if np.any(has_data):
        exceed = (arr > threshold) & ~np.isnan(arr)
        exceed_count = np.sum(exceed, axis=0)
        out[has_data] = exceed_count[has_data] / valid_count[has_data]
    return out


def align_valid_time(
    issue_time: np.ndarray,
    horizon_hours: np.ndarray,
) -> np.ndarray:
    """Compute ``valid_time = issue_time + horizon_hours * 1h``.

    Args:
        issue_time: Array of ``np.datetime64[ns]``.
        horizon_hours: Numeric array, may contain NaN. NaN inputs return NaT.

    Returns:
        ``np.datetime64[ns]`` array of the same length.
    """
    issue = np.asarray(issue_time, dtype="datetime64[ns]")
    h = np.asarray(horizon_hours, dtype=np.float64)
    out = np.full(issue.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    finite = ~np.isnan(h)
    if np.any(finite):
        delta_ns = (h[finite] * 3.6e12).astype("timedelta64[ns]")
        out[finite] = issue[finite] + delta_ns
    return out


def state_initialize(
    historical_dates: np.ndarray,
    historical_values: np.ndarray,
    forecast_issue_time: np.datetime64,
) -> tuple[float, np.datetime64]:
    """Return the latest (date, value) pair at or before ``forecast_issue_time``.

    Returns ``(NaN, NaT)`` if no historical record precedes the issue time.
    """
    dates = np.asarray(historical_dates, dtype="datetime64[ns]")
    values = np.asarray(historical_values, dtype=np.float64)
    issue = np.datetime64(forecast_issue_time, "ns")
    mask = dates <= issue
    if not np.any(mask):
        return float("nan"), np.datetime64("NaT")
    idx = np.argmax(dates[mask])
    init_value = float(values[mask][idx])
    init_time = dates[mask][idx]
    return init_value, init_time


def horizon_index_ranges(
    issue_times: np.ndarray,
    valid_times: np.ndarray,
    buckets: np.ndarray,
) -> dict[tuple[np.datetime64, str], tuple[np.datetime64, np.datetime64]]:
    """Group forecast rows by (issue_time, bucket) and return min/max valid_time.

    Returns a dict keyed by ``(issue_time, bucket)`` with values
    ``(horizon_start, horizon_end)``.
    """
    issues = np.asarray(issue_times, dtype="datetime64[ns]")
    valids = np.asarray(valid_times, dtype="datetime64[ns]")
    buckets_arr = np.asarray(buckets)
    n = issues.size
    if n == 0:
        return {}
    out: dict[tuple[np.datetime64, str], tuple[np.datetime64, np.datetime64]] = {}
    for i in range(n):
        key = (issues[i], str(buckets_arr[i]))
        if key not in out:
            out[key] = (valids[i], valids[i])
        else:
            lo, hi = out[key]
            out[key] = (min(lo, valids[i]), max(hi, valids[i]))
    return out


def quality_summary_by_group(
    quality_flags: np.ndarray,
    qc_groups: np.ndarray,
) -> dict[str, tuple[float, str]]:
    """Per-group pass fraction and concatenated fail reasons.

    A flag is considered "pass" if it equals ``"ok"``; everything else counts
    as a failure and is captured (deduplicated) in the fail-reasons string.
    """
    flags = np.asarray(quality_flags)
    groups = np.asarray(qc_groups)
    out: dict[str, tuple[float, str]] = {}
    for group in sorted({str(g) for g in groups}):
        mask = groups == group
        if not np.any(mask):
            continue
        group_flags = flags[mask]
        ok = np.array([str(f) == "ok" for f in group_flags])
        pass_fraction = float(ok.mean()) if ok.size else 1.0
        fails = sorted({str(f) for f in group_flags[~ok]}) if ok.size else []
        out[group] = (pass_fraction, ";".join(fails))
    return out
