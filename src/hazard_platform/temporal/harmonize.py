"""Temporal harmonization for aligning data to canonical time dimensions."""

from __future__ import annotations

import datetime

import pandas as pd


def assign_temporal_bounds(
    df: pd.DataFrame,
    strategy: str = "snapshot",
    date_col: str | None = None,
    valid_from: datetime.date | None = None,
    valid_to: datetime.date | None = None,
) -> pd.DataFrame:
    """Assign valid_from and valid_to columns based on temporal strategy.

    Args:
        df: Input DataFrame.
        strategy: Temporal strategy - 'snapshot' for static data (single validity
            period) or 'time_series' for data with a date column.
        date_col: Name of the date column (required for 'time_series' strategy).
        valid_from: Explicit valid_from date (used for 'snapshot' strategy).
        valid_to: Explicit valid_to date (None means open-ended / current).

    Returns:
        DataFrame with valid_from and valid_to columns added.

    Raises:
        ValueError: If strategy is 'time_series' but no date_col is provided.
    """
    result = df.copy()

    if strategy == "snapshot":
        if valid_from is None:
            valid_from = datetime.date(2020, 1, 1)
        result["valid_from"] = valid_from
        result["valid_to"] = valid_to
    elif strategy == "time_series":
        if date_col is None:
            raise ValueError("date_col is required for 'time_series' strategy")
        if date_col not in result.columns:
            raise ValueError(f"Column '{date_col}' not found in DataFrame")

        result["valid_from"] = pd.to_datetime(result[date_col]).dt.date
        result["valid_to"] = result["valid_from"]

        if date_col not in ("valid_from", "valid_to"):
            result = result.drop(columns=[date_col])
    else:
        raise ValueError(
            f"Unknown temporal strategy: '{strategy}'. Use 'snapshot' or 'time_series'."
        )

    return result


def generate_daily_range(
    start_date: datetime.date,
    end_date: datetime.date,
) -> list[datetime.date]:
    """Generate a list of daily dates between start and end (inclusive).

    Args:
        start_date: Start date.
        end_date: End date.

    Returns:
        List of dates from start_date to end_date inclusive.

    Raises:
        ValueError: If start_date > end_date.
    """
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    return [d.date() for d in dates]
