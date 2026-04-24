"""Wind-trigger refinement (Section 5).

``V_trig(x,t) = g_V(wind_speed, gust_factor, shedding_wind_support)``

The precursor framework produces ``wind_trigger_support`` from the effective
gust-scaled wind forcing. This module re-exposes it with optional refinement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import TriggerRefinementConfig
from hazard_platform.features.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_wind_trigger(
    trigger_df: pd.DataFrame,
    cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Refine the precursor wind trigger support.

    Args:
        trigger_df: DataFrame with ``wind_trigger_support``.
        cfg: Refinement config.

    Returns:
        DataFrame with ``wind_trigger`` in [0,1].
    """
    col = "wind_trigger_support"
    vals = trigger_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)

    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)
    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: trigger_df[_H3].values,
        _DATE: trigger_df[_DATE].values,
        "wind_trigger": np.clip(vals, 0.0, 1.0).round(4),
    })
