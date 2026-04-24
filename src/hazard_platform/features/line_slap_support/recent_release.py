"""Recent release support refinement (Section 3).

Re-exposes the 5G ``recent_release_support`` with optional shaping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.line_slap_support.config import TriggerRefinementConfig
from hazard_platform.features.line_slap_support import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_recent_release(
    trigger_df: pd.DataFrame, cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Pass-through or reshape the precursor ``recent_release_support``.

    Args:
        trigger_df: DataFrame with ``h3_index_res9, date,
            recent_release_support``.
        cfg: Refinement config.

    Returns:
        DataFrame with column ``recent_release_support`` clipped to [0,1].
    """
    col = "recent_release_support"
    vals = trigger_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)
    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)
    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))
    return pd.DataFrame({
        _H3: trigger_df[_H3].values, _DATE: trigger_df[_DATE].values,
        col: np.clip(vals, 0.0, 1.0).round(4),
    })
