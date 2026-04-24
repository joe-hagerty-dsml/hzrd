"""Liquid-equivalent precipitation and phase partition support.

Section H:
- P_liq(x,t) = f(P(x,t), temperature_phase_logic)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.ice_support.config import IcingClippingConfig, PrecipPhaseConfig


def compute_precipitation_phase(
    precip_mm: pd.Series,
    t_mean: pd.Series,
    cfg: PrecipPhaseConfig,
) -> pd.DataFrame:
    """Compute precipitation phase fractions.

    Linear partition: all rain above rain_threshold, all snow below
    snow_threshold, linear mix in between. Freezing rain fraction is
    the portion of rain in the freezing-rain temperature band.

    Args:
        precip_mm: Total precipitation (mm).
        t_mean: Mean temperature (C).
        cfg: Phase partition configuration.

    Returns:
        DataFrame with rain_fraction, snow_fraction, freezing_rain_fraction.
    """
    # Rain fraction: linear ramp from 0 at snow_threshold to 1 at rain_threshold
    total_range = cfg.rain_threshold_c - cfg.snow_threshold_c
    if total_range < 1e-10:
        rain_frac = np.where(t_mean >= cfg.rain_threshold_c, 1.0, 0.0)
    else:
        rain_frac = np.clip((t_mean - cfg.snow_threshold_c) / total_range, 0.0, 1.0)

    snow_frac = 1.0 - rain_frac

    # Freezing rain: portion of rain falling in the freezing-rain band
    fr_mask = (t_mean >= cfg.freezing_rain_min_c) & (t_mean <= cfg.freezing_rain_max_c)
    freezing_rain_frac = np.where(fr_mask, rain_frac * 0.8, 0.0)

    return pd.DataFrame({
        "rain_fraction": np.round(rain_frac, 4),
        "snow_fraction": np.round(snow_frac, 4),
        "freezing_rain_fraction": np.round(freezing_rain_frac, 4),
    }, index=precip_mm.index)


def compute_liquid_equivalent(
    precip_mm: pd.Series,
    rain_fraction: pd.Series,
    clipping: IcingClippingConfig,
    snow_water_ratio: float = 0.1,
) -> pd.Series:
    """Compute liquid-equivalent precipitation.

    For rain: liquid equivalent = precipitation.
    For snow: liquid equivalent = precipitation * snow_water_ratio.

    P_liq = P * rain_fraction + P * (1 - rain_fraction) * snow_water_ratio

    Args:
        precip_mm: Total precipitation (mm).
        rain_fraction: Fraction that is rain [0, 1].
        clipping: Clipping bounds.
        snow_water_ratio: Snow-to-water equivalent ratio.

    Returns:
        Liquid-equivalent precipitation (mm).
    """
    snow_fraction = 1.0 - rain_fraction
    p_liq = precip_mm * rain_fraction + precip_mm * snow_fraction * snow_water_ratio
    return p_liq.clip(clipping.liquid_equivalent_min, clipping.liquid_equivalent_max).round(3)
