"""Rebound opportunity support refinement (Section 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.line_slap_support.config import TriggerRefinementConfig
from hazard_platform.features.line_slap_support import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_rebound_opportunity(
    trigger_df: pd.DataFrame, cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Pass-through or reshape the precursor ``rebound_opportunity_support``."""
    col = "rebound_opportunity_support"
    vals = trigger_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)
    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)
    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))
    return pd.DataFrame({
        _H3: trigger_df[_H3].values, _DATE: trigger_df[_DATE].values,
        col: np.clip(vals, 0.0, 1.0).round(4),
    })
