"""Load-instability refinement (Section 6).

``L_inst(x,t) = g_L(S_r, L_snow, snow_persistence)``

Precursor framework produces ``load_instability_support`` from the radial snow
baseline + antecedent snow load + persistence days. This module re-exposes
that value with optional refinement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import TriggerRefinementConfig
from hazard_platform.features.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def refine_load_instability(
    instability_df: pd.DataFrame,
    cfg: TriggerRefinementConfig,
) -> pd.DataFrame:
    """Refine the precursor load instability support.

    Returns DataFrame with ``load_instability`` in [0,1].
    """
    col = "load_instability_support"
    vals = instability_df[col].fillna(0.0).clip(0.0, 1.0).values.astype(np.float64)

    if cfg.floor_threshold > 0.0:
        vals = np.where(vals < cfg.floor_threshold, 0.0, vals)
    if cfg.apply_sigmoid:
        vals = kernels.sigmoid(cfg.sigmoid_scale * (vals - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: instability_df[_H3].values,
        _DATE: instability_df[_DATE].values,
        "load_instability": np.clip(vals, 0.0, 1.0).round(4),
    })
