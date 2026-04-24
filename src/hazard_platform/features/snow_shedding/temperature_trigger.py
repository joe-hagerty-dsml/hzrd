"""Temperature-trigger refinement (Section 3).

The precursor framework (5E) produces a bounded ``temperature_trigger_support``
from the temperature transition, above-freezing transition, and wet-snow band
exit signals. This module re-exposes that value with optional post-processing
so Section 3 of the spec is satisfied with explicit model-level code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import TriggerRefinementConfig
from hazard_platform.features.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_temperature_trigger(
    trigger_df: pd.DataFrame,
    cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Refine the precursor temperature trigger support.

    ``T_trig(x,t) = g_T(precursor_T_trig_support)``

    Args:
        trigger_df: DataFrame with ``h3_index_res9, date,
            temperature_trigger_support`` (precursor output).
        cfg: Refinement config.

    Returns:
        DataFrame with ``h3_index_res9, date, temperature_trigger`` clipped
        to [0,1].
    """
    col = "temperature_trigger_support"
    vals = trigger_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)

    # Floor small values to zero
    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)

    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: trigger_df[_H3].values,
        _DATE: trigger_df[_DATE].values,
        "temperature_trigger": np.clip(vals, 0.0, 1.0).round(4),
    })
