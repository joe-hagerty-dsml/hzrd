"""Input validation for temporal kernels."""

from __future__ import annotations

import pandas as pd


def require_columns(df: pd.DataFrame, cols: list[str], *, context: str) -> None:
    """Raise KeyError if any of ``cols`` is missing from ``df``."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{context}: missing required columns {missing}")


def require_monotonic_time(times: pd.Series, *, context: str) -> None:
    """Raise ValueError if ``times`` is not non-decreasing."""
    if not pd.Series(times).is_monotonic_increasing:
        raise ValueError(f"{context}: time series must be non-decreasing")
