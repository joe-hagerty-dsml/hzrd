"""Freezing opportunity and near-freezing precipitation support.

Section H:
- F_opp(x,t) = f(T_mean, T_min, T_max) — continuous [0,1] freezing opportunity
- P_nf(x,t) = P(x,t) * F_opp(x,t) — precipitation weighted by freezing opportunity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.ice_support.config import FreezingThresholdsConfig, IcingClippingConfig


def compute_freezing_opportunity(
    t_mean: pd.Series,
    t_min: pd.Series,
    t_max: pd.Series,
    cfg: FreezingThresholdsConfig,
    clipping: IcingClippingConfig,
) -> pd.Series:
    """Compute continuous freezing opportunity index.

    F_opp is high when temperatures are near freezing (optimal for ice accretion).
    Uses a trapezoidal membership function centered on the near-freeze band.

    Args:
        t_mean: Mean temperature (C).
        t_min: Minimum temperature (C).
        t_max: Maximum temperature (C).
        cfg: Freezing threshold configuration.
        clipping: Clipping bounds.

    Returns:
        Freezing opportunity index [0, 1].
    """
    lo = cfg.near_freeze_lower_c
    hi = cfg.near_freeze_upper_c
    band_width = hi - lo

    # Fraction of day in near-freeze band (proxy using mean relative to band)
    dist_from_center = np.abs(t_mean - (lo + hi) / 2)
    f_opp = np.clip(1.0 - dist_from_center / (band_width + 1e-10), 0.0, 1.0)

    # Boost if Tmin crosses freeze threshold (actual freeze occurred)
    cross_boost = np.where(t_min < cfg.freeze_threshold_c, 0.2, 0.0)
    # Boost if diurnal range spans freeze threshold
    straddle = np.where((t_min < cfg.freeze_threshold_c) & (t_max > cfg.freeze_threshold_c), 0.15, 0.0)

    f_opp = f_opp + cross_boost + straddle
    return pd.Series(
        np.clip(f_opp, clipping.freezing_opportunity_min, clipping.freezing_opportunity_max),
        index=t_mean.index,
    ).round(4)


def compute_near_freezing_flag(
    t_mean: pd.Series,
    cfg: FreezingThresholdsConfig,
) -> pd.Series:
    """Compute boolean near-freezing flag.

    Args:
        t_mean: Mean temperature (C).
        cfg: Freezing threshold configuration.

    Returns:
        Boolean series: True if temperature in near-freeze band.
    """
    return (t_mean >= cfg.near_freeze_lower_c) & (t_mean <= cfg.near_freeze_upper_c)


def compute_near_freezing_precipitation(
    precip_mm: pd.Series,
    freezing_opportunity: pd.Series,
    clipping: IcingClippingConfig,
) -> pd.Series:
    """Compute near-freezing precipitation.

    P_nf(x,t) = P(x,t) * F_opp(x,t)

    Args:
        precip_mm: Precipitation (mm).
        freezing_opportunity: Freezing opportunity [0, 1].
        clipping: Clipping bounds.

    Returns:
        Near-freezing precipitation (mm).
    """
    p_nf = precip_mm * freezing_opportunity
    return p_nf.clip(lower=0.0).round(3)
