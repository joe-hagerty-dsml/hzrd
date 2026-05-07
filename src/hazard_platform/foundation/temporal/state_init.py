"""State-initialization helpers (pandas DataFrame interop).

Pipelines that need to initialize a state from history call these helpers
to pull the latest record per group, or to fall back to a per-(group,
calendar-bin) climatology mean when no history is available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def initialize_from_latest(
    history: pd.DataFrame,
    *,
    time_col: str,
    value_col: str,
    group_cols: list[str],
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Per group, return the latest record at or before ``as_of``.

    Args:
        history: Long-format frame with one row per (group, time).
        time_col: Name of the timestamp column.
        value_col: Name of the value column.
        group_cols: Column names that identify a group (e.g. cell + variable).
        as_of: Cutoff timestamp; only rows with ``time <= as_of`` are
            considered. ``None`` uses the entire series.

    Returns:
        Frame with one row per group, columns ``group_cols + [time_col, value_col]``.
        Groups with no qualifying history are omitted.
    """
    if history.empty:
        return history.iloc[0:0][group_cols + [time_col, value_col]].copy()
    df = history[group_cols + [time_col, value_col]].copy()
    df[time_col] = pd.to_datetime(df[time_col])
    if as_of is not None:
        df = df[df[time_col] <= pd.Timestamp(as_of)]
    if df.empty:
        return df
    df = df.sort_values(group_cols + [time_col])
    return df.groupby(group_cols, as_index=False).tail(1).reset_index(drop=True)


def initialize_from_climatology(
    climatology: pd.DataFrame,
    *,
    group_cols: list[str],
    bin_col: str,
    value_col: str,
    target_bin: int,
) -> pd.DataFrame:
    """Per group, return the climatological value for ``target_bin``.

    Args:
        climatology: Long-format frame with one row per (group, calendar-bin).
        group_cols: Column names identifying a group (e.g. cell + variable).
        bin_col: Calendar-bin column (month, day-of-year, season label).
        value_col: Name of the climatology value column.
        target_bin: Bin label to extract (e.g. 4 for April).

    Returns:
        Frame with one row per group, columns ``group_cols + [value_col]``.
    """
    if climatology.empty:
        return climatology.iloc[0:0][group_cols + [value_col]].copy()
    rows = climatology[climatology[bin_col] == target_bin]
    return (
        rows.groupby(group_cols, as_index=False)[value_col]
        .mean()
        .reset_index(drop=True)
    )


def initialize_with_fallback(
    history: pd.DataFrame,
    climatology: pd.DataFrame | None,
    *,
    time_col: str,
    value_col: str,
    group_cols: list[str],
    bin_col: str | None,
    target_bin: int | None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Latest-history per group, falling back to climatology where missing.

    Adds a ``init_source`` column that is one of ``"history"``,
    ``"climatology"``, or ``"missing"``.
    """
    latest = initialize_from_latest(
        history, time_col=time_col, value_col=value_col,
        group_cols=group_cols, as_of=as_of,
    )
    latest = latest.assign(init_source="history")

    if climatology is None or bin_col is None or target_bin is None:
        return latest

    clim = initialize_from_climatology(
        climatology, group_cols=group_cols, bin_col=bin_col,
        value_col=value_col, target_bin=target_bin,
    ).assign(init_source="climatology")

    if latest.empty:
        return clim
    merged = clim.merge(
        latest[group_cols], on=group_cols, how="left", indicator=True,
    )
    only_clim = clim[merged["_merge"].to_numpy() == "left_only"]
    out = pd.concat(
        [latest[group_cols + [value_col, "init_source"]],
         only_clim[group_cols + [value_col, "init_source"]]],
        ignore_index=True,
    )
    return out.assign(**{value_col: out[value_col].astype(np.float64)})
