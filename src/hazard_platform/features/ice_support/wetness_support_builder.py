"""Wetness retention support for ice accretion.

Section H:
- W_ret(x,t) = f(RH(x,t), T_mean(x,t))
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.ice_support.config import IcingClippingConfig


def compute_wetness_retention(
    humidity_mean_pct: pd.Series,
    temperature_mean_c: pd.Series,
    clipping: IcingClippingConfig,
    rh_threshold: float = 70.0,
) -> pd.Series:
    """Compute wetness retention index for icing.

    Higher humidity + near-freezing temperatures = better retention of
    liquid water on surfaces before freezing.

    W_ret = hum_score * temp_score

    Args:
        humidity_mean_pct: Mean relative humidity (%).
        temperature_mean_c: Mean temperature (C).
        clipping: Clipping bounds.
        rh_threshold: Minimum RH for significant retention.

    Returns:
        Wetness retention index [0, 1].
    """
    # Humidity score: ramps from 0 at rh_threshold to 1 at 100%
    hum_score = np.clip((humidity_mean_pct - rh_threshold) / (100.0 - rh_threshold + 1e-10), 0.0, 1.0)

    # Temperature score: peaks near 0C, falls off for warm or very cold
    temp_score = np.exp(-0.5 * ((temperature_mean_c - 0.0) / 3.0) ** 2)

    w_ret = hum_score * temp_score
    return pd.Series(
        np.clip(w_ret, clipping.wetness_retention_min, clipping.wetness_retention_max),
        index=humidity_mean_pct.index,
    ).round(4)
