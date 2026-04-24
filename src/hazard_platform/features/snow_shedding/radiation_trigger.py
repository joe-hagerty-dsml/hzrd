"""Radiation-trigger refinement (Section 4).

``R_trig(x,t) = g_R(radiation, surface_warming_support)``

The precursor framework already produces a combined
``radiation_trigger_support`` built from surface warming + solar release.
This module re-exposes it with optional refinement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import TriggerRefinementConfig
from hazard_platform.features.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_radiation_trigger(
    trigger_df: pd.DataFrame,
    cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Refine the precursor radiation trigger support.

    Args:
        trigger_df: DataFrame with ``radiation_trigger_support``.
        cfg: Refinement config.

    Returns:
        DataFrame with ``radiation_trigger`` in [0,1].
    """
    col = "radiation_trigger_support"
    vals = trigger_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)

    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)
    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: trigger_df[_H3].values,
        _DATE: trigger_df[_DATE].values,
        "radiation_trigger": np.clip(vals, 0.0, 1.0).round(4),
    })
