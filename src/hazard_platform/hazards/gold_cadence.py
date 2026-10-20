"""The daily contract between the wind hazard's gold and its consumers.

Three hazards read ``gold.grid_daily_wind`` as an input: Salt Spray,
Thermal Sag and Wind Fatigue. Each joins it onto its own met frame on
``(h3_index_res9, date)`` and calls ``drop_duplicates(subset=keys)``
first, because the join must not fan out.

That was correct for as long as the wind hazard could only produce one row
per cell-day. It now accepts sub-daily input, so an hourly run produces
twenty-four rows per cell-day - and ``drop_duplicates`` keeps **whichever
one sorts first**. Not the peak, not the mean: the midnight reading, used
as the whole day's wind, with no warning. For Wind Fatigue that is
particularly bad, because its excitation window is a narrow 1-7 m/s band
and the speed source decides which days count at all; its own log message
already says so.

Aggregating silently would be worse than refusing. A daily peak and a
daily mean of an hourly series are different models - the peak is right
for a loading hazard and the mean is right for an exposure one - and
picking one on the consumer's behalf would bury that choice. So this
refuses, and names the aggregation the caller has to make.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["assert_daily_gold"]


def assert_daily_gold(
    gold: pd.DataFrame,
    *,
    source: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
) -> None:
    """Raise if ``gold`` carries more than one row per cell-day.

    Args:
        gold: An upstream hazard's gold frame, about to be joined on
            ``(cell, date)``.
        source: Name of the frame, for the message - e.g. ``"wind gold"``.
        cell_col: Spatial key.
        date_col: Daily key.

    Raises:
        ValueError: Naming the offending cell-day and the fix.
    """
    if gold is None or len(gold) == 0:
        return
    if cell_col not in gold.columns or date_col not in gold.columns:
        return
    dates = pd.to_datetime(gold[date_col]).dt.normalize()
    counts = gold.groupby([gold[cell_col], dates]).size()
    worst = int(counts.max())
    if worst <= 1:
        return
    cell, day = counts.idxmax()
    raise ValueError(
        f"{source} has {worst} rows for cell {cell} on "
        f"{pd.Timestamp(day):%Y-%m-%d}, so it is SUB-DAILY. Joining it on "
        f"({cell_col}, {date_col}) drops all but one row per day, keeping "
        "whichever sorts first - the midnight value standing in for the "
        "whole day. Aggregate it to one row per cell-day first, choosing "
        "the reduction deliberately: 'max' for a loading or extreme term, "
        "'mean' for an exposure or dose term."
    )
