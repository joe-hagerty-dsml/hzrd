"""Retention-loss refinement (Section 7).

``Ret_loss(x,t) = g_ret(temperature_transition, radiation, humidity)``

Precursor framework produces ``retention_loss_support`` from the weighted
combination of temperature trigger, radiation trigger, and humidity dryness.
This module re-exposes that value with optional refinement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import TriggerRefinementConfig
from hazard_platform.features.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_retention_loss(
    retention_df: pd.DataFrame,
    cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Refine the precursor retention loss support.

    Returns DataFrame with ``retention_loss`` in [0,1].
    """
    col = "retention_loss_support"
    vals = retention_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)

    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)
    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: retention_df[_H3].values,
        _DATE: retention_df[_DATE].values,
        "retention_loss": np.clip(vals, 0.0, 1.0).round(4),
    })
