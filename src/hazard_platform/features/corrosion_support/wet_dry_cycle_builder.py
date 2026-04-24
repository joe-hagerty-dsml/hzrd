"""Wet-dry cycle builder for atmospheric corrosion support.

Computes wet-dry transition counts over rolling windows.
Wet-dry cycling accelerates corrosion by repeatedly wetting and
drying the surface, concentrating corrosive species.

Section I mathematical definitions:
- WD_cycle(x,t) = count of wet->dry and dry->wet transitions
  over a rolling window ending at time t.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.corrosion_support.config import CorrosionClippingConfig

logger = logging.getLogger(__name__)


def compute_wet_dry_cycles(
    wet_state: pd.Series,
    h3_index: pd.Series,
    dates: pd.Series,
    window_days: int = 30,
    clipping: CorrosionClippingConfig | None = None,
) -> pd.Series:
    """Compute rolling wet-dry cycle counts.

    A cycle is counted each time the wet state transitions from
    wet to dry or dry to wet within the rolling window.

    Args:
        wet_state: Boolean series of wet states.
        h3_index: H3 cell index for grouping.
        dates: Date series for ordering.
        window_days: Rolling window size in days.
        clipping: Clipping bounds.

    Returns:
        Series of wet-dry cycle counts.
    """
    if clipping is None:
        clipping = CorrosionClippingConfig()

    df = pd.DataFrame({
        "h3_index_res9": h3_index.values,
        "date": dates.values,
        "wet_state": wet_state.values,
    }).sort_values(["h3_index_res9", "date"])

    results = []
    for _, group in df.groupby("h3_index_res9"):
        wet_arr = group["wet_state"].astype(int).values
        n = len(wet_arr)
        cycle_counts = np.zeros(n, dtype=int)

        # Compute transitions: |wet(t) - wet(t-1)|
        transitions = np.abs(np.diff(wet_arr))

        for i in range(n):
            start = max(0, i - window_days + 1)
            if i == 0:
                cycle_counts[i] = 0
            else:
                cycle_counts[i] = int(transitions[start:i].sum())

        results.append(pd.Series(
            np.clip(cycle_counts, clipping.wet_dry_cycle_min, clipping.wet_dry_cycle_max),
            index=group.index,
        ))

    if not results:
        return pd.Series(dtype=int)

    return pd.concat(results).sort_index()
