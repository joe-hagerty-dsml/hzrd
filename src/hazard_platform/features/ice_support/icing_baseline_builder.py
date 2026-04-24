"""Icing favorability baseline support.

Section H:
- I_base(x,t) = f(P_nf, eta_ice, W_ret)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.ice_support.config import IcingClippingConfig


def compute_icing_baseline(
    near_freezing_precip: pd.Series,
    icing_efficiency: pd.Series,
    wetness_retention: pd.Series,
    clipping: IcingClippingConfig,
    w_precip: float = 0.40,
    w_efficiency: float = 0.35,
    w_retention: float = 0.25,
) -> pd.Series:
    """Compute icing favorability baseline index.

    I_base = w1 * norm(P_nf) + w2 * eta_ice + w3 * W_ret

    Near-freezing precipitation is normalized; efficiency and retention
    are already [0,1].

    Args:
        near_freezing_precip: Near-freezing precipitation (mm).
        icing_efficiency: Icing efficiency [0, 1].
        wetness_retention: Wetness retention [0, 1].
        clipping: Clipping bounds.
        w_precip: Precipitation weight.
        w_efficiency: Efficiency weight.
        w_retention: Retention weight.

    Returns:
        Icing baseline index [0, 1].
    """
    # Normalize precipitation
    p_max = near_freezing_precip.max()
    if p_max > 1e-10:
        p_norm = near_freezing_precip / p_max
    else:
        p_norm = pd.Series(0.0, index=near_freezing_precip.index)

    total_w = w_precip + w_efficiency + w_retention
    baseline = (
        w_precip * p_norm
        + w_efficiency * icing_efficiency
        + w_retention * wetness_retention
    ) / max(total_w, 1e-10)

    return baseline.clip(clipping.icing_baseline_min, clipping.icing_baseline_max).round(4)
