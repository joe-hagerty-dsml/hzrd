"""Thermal baseline support builder.

Computes solar thermal loading and thermal favorability baseline indices.

Section G:
- Q_solar_support(x,t) = f(Rad(x,t), T_mean(x,t), VPD(x,t))
- C_thermal_base(x,t) = f(T_mean(x,t), DeltaT(x,t), Rad(x,t))
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.thermal_support.config import ThermalClippingConfig

logger = logging.getLogger(__name__)


def compute_solar_thermal_loading(
    radiation_wm2: pd.Series,
    t_mean_c: pd.Series,
    vpd_kpa: pd.Series,
    clipping: ThermalClippingConfig,
    w_rad: float = 0.50,
    w_temp: float = 0.35,
    w_vpd: float = 0.15,
) -> pd.Series:
    """Compute solar thermal loading support index.

    Q_solar = w_rad * norm(Rad) + w_temp * norm(T) + w_vpd * norm(VPD)

    Captures combined radiative + thermal + moisture stress potential.

    Args:
        radiation_wm2: Surface radiation (W/m2).
        t_mean_c: Mean temperature (C).
        vpd_kpa: Vapor pressure deficit (kPa).
        clipping: Clipping bounds.
        w_rad: Radiation weight.
        w_temp: Temperature weight.
        w_vpd: VPD weight.

    Returns:
        Solar thermal loading index [0, 1].
    """
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        if rng < 1e-10:
            return pd.Series(0.5, index=s.index)
        return (s - s.min()) / rng

    total_w = w_rad + w_temp + w_vpd
    loading = (
        w_rad * _norm(radiation_wm2)
        + w_temp * _norm(t_mean_c)
        + w_vpd * _norm(vpd_kpa)
    ) / max(total_w, 1e-10)

    return loading.clip(
        clipping.solar_loading_min, clipping.solar_loading_max,
    ).round(4)


def compute_thermal_favorability_baseline(
    t_mean_c: pd.Series,
    diurnal_range_c: pd.Series,
    radiation_wm2: pd.Series,
    clipping: ThermalClippingConfig,
    w_temp: float = 0.40,
    w_diurnal: float = 0.35,
    w_rad: float = 0.25,
) -> pd.Series:
    """Compute thermal favorability baseline index.

    C_thermal_base = f(T_mean, DeltaT, Rad)

    Higher values indicate conditions more favorable for thermal stress:
    - Higher absolute temperature
    - Larger diurnal swing (thermal cycling)
    - Higher radiation loading

    Args:
        t_mean_c: Mean temperature (C).
        diurnal_range_c: Diurnal temperature range (C).
        radiation_wm2: Surface radiation (W/m2).
        clipping: Clipping bounds.
        w_temp: Temperature weight.
        w_diurnal: Diurnal range weight.
        w_rad: Radiation weight.

    Returns:
        Thermal favorability index [0, 1].
    """
    def _norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        if rng < 1e-10:
            return pd.Series(0.5, index=s.index)
        return (s - s.min()) / rng

    # Temperature: use absolute value deviation from moderate (higher extremes = more stress)
    t_stress = np.abs(t_mean_c - 15.0)  # stress increases away from 15C
    total_w = w_temp + w_diurnal + w_rad

    baseline = (
        w_temp * _norm(t_stress)
        + w_diurnal * _norm(diurnal_range_c)
        + w_rad * _norm(radiation_wm2)
    ) / max(total_w, 1e-10)

    return baseline.clip(
        clipping.thermal_baseline_min, clipping.thermal_baseline_max,
    ).round(4)
