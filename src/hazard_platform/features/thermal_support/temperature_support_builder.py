"""Temperature support builder.

Computes derived mean temperature and ensures Tmin/Tmax consistency.

Section G:
- T_mean(x,t) = 0.5 * (T_min(x,t) + T_max(x,t))
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.thermal_support.config import ThermalClippingConfig

logger = logging.getLogger(__name__)


def derive_mean_temperature(
    t_min: pd.Series,
    t_max: pd.Series,
) -> pd.Series:
    """Derive mean temperature from min and max.

    T_mean(x,t) = 0.5 * (T_min(x,t) + T_max(x,t))

    Args:
        t_min: Minimum temperature (C).
        t_max: Maximum temperature (C).

    Returns:
        Mean temperature (C).
    """
    return ((t_min + t_max) / 2.0).round(2)


def validate_tmin_tmax(
    t_min: pd.Series,
    t_max: pd.Series,
    clipping: ThermalClippingConfig,
) -> tuple[pd.Series, pd.Series]:
    """Validate and clip temperature min/max.

    Ensures Tmin <= Tmax and both within physical bounds.

    Args:
        t_min: Minimum temperature.
        t_max: Maximum temperature.
        clipping: Clipping bounds.

    Returns:
        Tuple of (cleaned Tmin, cleaned Tmax).
    """
    t_min_clean = t_min.clip(clipping.temp_min_c, clipping.temp_max_c)
    t_max_clean = t_max.clip(clipping.temp_min_c, clipping.temp_max_c)
    # Enforce Tmin <= Tmax
    swap_mask = t_min_clean > t_max_clean
    if swap_mask.any():
        logger.warning("Swapping %d rows where Tmin > Tmax", swap_mask.sum())
        temp = t_min_clean[swap_mask].copy()
        t_min_clean[swap_mask] = t_max_clean[swap_mask]
        t_max_clean[swap_mask] = temp
    return t_min_clean.round(2), t_max_clean.round(2)
