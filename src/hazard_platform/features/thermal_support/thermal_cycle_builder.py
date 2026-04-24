"""Thermal cycle support builder.

Computes diurnal range, freeze-thaw cycling, and threshold indicators.

Section G:
- DeltaT(x,t) = T_max(x,t) - T_min(x,t)
- I_hot(x,t) = 1[T_max(x,t) > T_hot_threshold]
- I_freeze(x,t) = 1[T_min(x,t) < T_freeze_threshold]
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.thermal_support.config import (
    ThermalClippingConfig,
    ThermalCycleConfig,
    ThermalThresholdsConfig,
)

logger = logging.getLogger(__name__)


def compute_diurnal_range(
    t_min: pd.Series,
    t_max: pd.Series,
    clipping: ThermalCycleConfig | None = None,
) -> pd.Series:
    """Compute diurnal temperature range.

    DeltaT(x,t) = T_max(x,t) - T_min(x,t)

    Args:
        t_min: Minimum temperature (C).
        t_max: Maximum temperature (C).
        clipping: Cycle config with clip bounds.

    Returns:
        Diurnal range (C), clipped nonnegative.
    """
    dt = (t_max - t_min).clip(lower=0.0)
    if clipping:
        dt = dt.clip(clipping.diurnal_range_clip_min_c, clipping.diurnal_range_clip_max_c)
    return dt.round(2)


def compute_hot_day_flags(
    t_max: pd.Series,
    thresholds: ThermalThresholdsConfig,
) -> pd.DataFrame:
    """Compute hot day and extreme hot day indicators.

    I_hot(x,t) = 1[T_max > T_hot_threshold]
    I_extreme_hot(x,t) = 1[T_max > T_extreme_hot_threshold]

    Args:
        t_max: Maximum temperature (C).
        thresholds: Threshold config.

    Returns:
        DataFrame with is_hot_day, is_extreme_hot_day.
    """
    return pd.DataFrame({
        "is_hot_day": t_max > thresholds.hot_day_threshold_c,
        "is_extreme_hot_day": t_max > thresholds.extreme_hot_threshold_c,
    })


def compute_freeze_flags(
    t_min: pd.Series,
    thresholds: ThermalThresholdsConfig,
) -> pd.DataFrame:
    """Compute freeze and hard freeze indicators.

    I_freeze(x,t) = 1[T_min < T_freeze_threshold]
    I_hard_freeze(x,t) = 1[T_min < T_hard_freeze_threshold]

    Args:
        t_min: Minimum temperature (C).
        thresholds: Threshold config.

    Returns:
        DataFrame with is_freeze_day, is_hard_freeze_day.
    """
    return pd.DataFrame({
        "is_freeze_day": t_min < thresholds.freeze_threshold_c,
        "is_hard_freeze_day": t_min < thresholds.hard_freeze_threshold_c,
    })


def compute_freeze_thaw_cycle(
    t_min: pd.Series,
    t_max: pd.Series,
    cycle_cfg: ThermalCycleConfig,
) -> pd.Series:
    """Compute freeze-thaw cycle indicator.

    A freeze-thaw cycle occurs when Tmin < threshold AND Tmax > threshold
    on the same day (temperature crosses threshold within 24h).

    Args:
        t_min: Minimum temperature (C).
        t_max: Maximum temperature (C).
        cycle_cfg: Cycle configuration.

    Returns:
        Boolean series: True if freeze-thaw cycle occurred.
    """
    threshold = cycle_cfg.freeze_thaw_threshold_c
    return (t_min < threshold) & (t_max > threshold)
