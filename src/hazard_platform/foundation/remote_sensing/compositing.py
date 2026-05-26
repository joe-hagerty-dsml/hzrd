"""Temporal compositing.

Collapse multiple observations of the same cell+variable within a time bucket
into a single representative value. ``composite_daily`` buckets by calendar
day; ``composite_window`` buckets into fixed windows (e.g. 8-day MODIS-style
composites). NaN observations (e.g. masked clouds) are ignored by the
reducers, so a window with any clear view still composites.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_GROUP_COLS = ("h3_index_res9", "variable")
_METHODS = ("mean", "median", "max_value", "nearest_date")


def _reduce(group: pd.DataFrame, *, method: str, value_col: str, date_col: str) -> float:
    vals = group[value_col].to_numpy(dtype=np.float64)
    if np.all(np.isnan(vals)):
        return float("nan")
    if method == "mean":
        return float(np.nanmean(vals))
    if method == "median":
        return float(np.nanmedian(vals))
    if method == "max_value":
        return float(np.nanmax(vals))
    # nearest_date: the latest non-NaN observation in the bucket.
    sub = group.loc[group[value_col].notna()].sort_values(date_col)
    return float(sub[value_col].iloc[-1])


def composite_daily(
    data: pd.DataFrame,
    *,
    method: str = "mean",
    value_col: str = "observation_value",
    date_col: str = "date",
    group_cols: tuple[str, ...] = _GROUP_COLS,
) -> pd.DataFrame:
    """Composite to one value per cell+variable+day."""
    return composite_window(
        data, window="1d", method=method, value_col=value_col,
        date_col=date_col, group_cols=group_cols,
    )


def composite_window(
    data: pd.DataFrame,
    *,
    window: str = "8d",
    method: str = "mean",
    value_col: str = "observation_value",
    date_col: str = "date",
    group_cols: tuple[str, ...] = _GROUP_COLS,
) -> pd.DataFrame:
    """Composite to ``window`` (e.g. '3d', '8d', '30d') with ``method``.

    Args:
        data: Long observation frame with ``group_cols`` + ``date_col`` + ``value_col``.
        window: Offset of the form digits + 'd'; the bucket each date floors into.
        method: One of ``mean`` / ``median`` / ``max_value`` / ``nearest_date``.
        value_col: Value column to composite.
        date_col: Date column used for bucketing.
        group_cols: Columns identifying a cell+variable stream.

    Returns:
        One row per (``group_cols``, ``window_start``) with the composited
        ``value_col`` and a ``window_start`` date column.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}; got {method!r}")
    if len(data) == 0:
        return pd.DataFrame(columns=[*group_cols, "window_start", value_col])

    n_days = int(window.lower().rstrip("d"))
    df = data.copy()
    dates = pd.to_datetime(df[date_col])
    epoch = pd.Timestamp("1970-01-01")
    bucket = (dates - epoch).dt.days // n_days
    df["window_start"] = epoch + pd.to_timedelta(bucket * n_days, unit="D")

    records = []
    for keys, group in df.groupby([*group_cols, "window_start"]):
        value = _reduce(group, method=method, value_col=value_col, date_col=date_col)
        rec = dict(zip([*group_cols, "window_start"], keys, strict=True))
        rec[value_col] = value
        records.append(rec)
    return pd.DataFrame(records)
