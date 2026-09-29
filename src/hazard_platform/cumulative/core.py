"""Core cumulative-hazard accumulator.

For any hazard's per-cell daily gold table, :func:`accumulate_hazard`
appends a uniform set of cumulative columns:

- ``{H}_cumulative_total``     — running sum from the start of record
- ``{H}_cumulative_{N}d``      — rolling-sum cumulative over the last N days
- ``{H}_running_mean_{N}d``    — rolling mean over the last N days
- ``{H}_exceedance_count_{N}d``— count of days in the last N where H > threshold
- ``{H}_peak_to_date``         — running max (worst day so far)
- ``{H}_consecutive_above``    — current run length of consecutive days > threshold

Every column is computed **per cell**, so the temporal structure of the
hazard is preserved across the platform's H3 grid. The implementation
delegates to ``foundation.temporal.rolling`` for the underlying math so
this layer stays a thin "hazard-flavoured" accumulator over the canonical
foundation primitives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hazard_platform.foundation.temporal.persistence import consecutive_above
from hazard_platform.foundation.temporal.rolling import (
    rolling_exceedance_count,
    rolling_mean,
    rolling_sum,
)


@dataclass(frozen=True)
class CumulativeHazardConfig:
    """Configuration for :func:`accumulate_hazard`."""

    #: Rolling-window lengths (days) for the cumulative columns.
    windows: tuple[int, ...] = (7, 30, 90, 365)
    #: Threshold above which a day counts as an "exceedance" / a hazardous day.
    exceedance_threshold: float = 0.5


def accumulate_hazard(
    gold: pd.DataFrame,
    *,
    hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    config: CumulativeHazardConfig | None = None,
) -> pd.DataFrame:
    """Return ``gold`` with cumulative columns appended for ``hazard_col``.

    Every cumulative column is named ``{hazard_col}_<suffix>``. The function
    is idempotent: re-running it does not add a second copy of any column,
    it overwrites in place.
    """
    cfg = config or CumulativeHazardConfig()

    if hazard_col not in gold.columns:
        raise KeyError(f"{hazard_col!r} not in gold; columns: {list(gold.columns)[:10]} …")
    for required in (cell_col, date_col):
        if required not in gold.columns:
            raise KeyError(f"{required!r} not in gold")

    out = gold.copy()
    out[date_col] = pd.to_datetime(out[date_col])

    def _apply(g: pd.DataFrame) -> pd.DataFrame:
        x = g[hazard_col].to_numpy(dtype=np.float64)
        g = g.copy()
        g[f"{hazard_col}_cumulative_total"] = np.cumsum(np.nan_to_num(x))
        g[f"{hazard_col}_peak_to_date"] = np.maximum.accumulate(
            np.nan_to_num(x, nan=-np.inf)
        )
        # Replace the -inf sentinel with NaN for cells with no observation yet.
        g[f"{hazard_col}_peak_to_date"] = g[
            f"{hazard_col}_peak_to_date"
        ].replace(-np.inf, np.nan)
        g[f"{hazard_col}_consecutive_above"] = consecutive_above(
            x, cfg.exceedance_threshold,
        )
        for w in cfg.windows:
            g[f"{hazard_col}_cumulative_{w}d"] = rolling_sum(x, w)
            g[f"{hazard_col}_running_mean_{w}d"] = rolling_mean(x, w)
            g[f"{hazard_col}_exceedance_count_{w}d"] = rolling_exceedance_count(
                x, w, cfg.exceedance_threshold,
            )
        return g

    out = out.sort_values([cell_col, date_col]).reset_index(drop=True)
    decorated = [
        _apply(sub) for _, sub in out.groupby(cell_col, sort=False)
    ]
    return pd.concat(decorated, ignore_index=True)


def stamp_cumulative_columns_added(
    gold: pd.DataFrame, hazard_col: str, config: CumulativeHazardConfig | None = None,
) -> list[str]:
    """Return the column names that :func:`accumulate_hazard` will add for ``hazard_col``."""
    cfg = config or CumulativeHazardConfig()
    cols = [
        f"{hazard_col}_cumulative_total",
        f"{hazard_col}_peak_to_date",
        f"{hazard_col}_consecutive_above",
    ]
    for w in cfg.windows:
        cols.extend([
            f"{hazard_col}_cumulative_{w}d",
            f"{hazard_col}_running_mean_{w}d",
            f"{hazard_col}_exceedance_count_{w}d",
        ])
    return cols
