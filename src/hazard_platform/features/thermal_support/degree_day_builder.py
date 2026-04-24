"""Degree day support builder.

Computes heating and cooling degree day accumulations.

Section G:
- HDD(x,t) = max(0, T_base_heat - T_mean(x,t))
- CDD(x,t) = max(0, T_mean(x,t) - T_base_cool)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.thermal_support.config import (
    ThermalClippingConfig,
    ThermalThresholdsConfig,
)

logger = logging.getLogger(__name__)


def compute_heating_degree_days(
    t_mean: pd.Series,
    thresholds: ThermalThresholdsConfig,
    clipping: ThermalClippingConfig,
) -> pd.Series:
    """Compute heating degree days.

    HDD(x,t) = max(0, T_base_heat - T_mean(x,t))

    Args:
        t_mean: Mean temperature (C).
        thresholds: Threshold config with base temperature.
        clipping: Clipping bounds.

    Returns:
        HDD values (degree-days), clipped.
    """
    hdd = (thresholds.base_heat_c - t_mean).clip(lower=0.0)
    return hdd.clip(0, clipping.hdd_max).round(2)


def compute_cooling_degree_days(
    t_mean: pd.Series,
    thresholds: ThermalThresholdsConfig,
    clipping: ThermalClippingConfig,
) -> pd.Series:
    """Compute cooling degree days.

    CDD(x,t) = max(0, T_mean(x,t) - T_base_cool)

    Args:
        t_mean: Mean temperature (C).
        thresholds: Threshold config with base temperature.
        clipping: Clipping bounds.

    Returns:
        CDD values (degree-days), clipped.
    """
    cdd = (t_mean - thresholds.base_cool_c).clip(lower=0.0)
    return cdd.clip(0, clipping.cdd_max).round(2)
