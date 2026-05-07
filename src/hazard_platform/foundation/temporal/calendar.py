"""Calendar / season helpers for climatology binning."""

from __future__ import annotations

import numpy as np
import pandas as pd

_SEASON_BY_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}


def _to_datetimeindex(dates) -> pd.DatetimeIndex:
    if isinstance(dates, pd.DatetimeIndex):
        return dates
    return pd.DatetimeIndex(pd.to_datetime(dates))


def day_of_year(dates) -> np.ndarray:
    """Integer day-of-year in ``1..366``."""
    return _to_datetimeindex(dates).dayofyear.to_numpy()


def season_label(dates) -> np.ndarray:
    """Three-letter season label (``DJF``, ``MAM``, ``JJA``, ``SON``)."""
    months = _to_datetimeindex(dates).month
    return np.array([_SEASON_BY_MONTH[m] for m in months])


def water_year(dates) -> np.ndarray:
    """USGS-style water year (Oct 1 to Sep 30, labelled by ending year)."""
    idx = _to_datetimeindex(dates)
    return np.where(idx.month >= 10, idx.year + 1, idx.year)
