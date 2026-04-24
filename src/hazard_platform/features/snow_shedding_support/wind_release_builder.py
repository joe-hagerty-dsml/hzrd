"""Wind-driven dislodgement support builders.

Captures the wind-forcing regime that favors aerodynamic stripping or
shaking loose of accumulated snow, using the harmonized wind speed,
a cell-level gust factor, and an optional direction-based modifier.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    SheddingClippingConfig, WindReleaseConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_shedding_wind_support(
    wind_speed: pd.DataFrame,
    gust_factor: pd.DataFrame,
    cfg: WindReleaseConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Combine wind speed and cell-level gust factor into a [0,1] wind support.

    ``S_wind(x,t) = clip((V_eff - V_thresh) / (V_sat - V_thresh))^shear``

    with ``V_eff = wind_speed * gust_factor``.

    Args:
        wind_speed: DataFrame with ``wind_speed_mps`` (daily).
        gust_factor: DataFrame with cell-level ``gust_factor`` (static).
        cfg: Wind release config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, shedding_wind_support``.
    """
    if "gust_factor" not in gust_factor.columns:
        gust_df = wind_speed[[_H3]].drop_duplicates().assign(gust_factor=cfg.gust_factor_default)
    else:
        gust_df = gust_factor[[_H3, "gust_factor"]].drop_duplicates(subset=[_H3])

    merged = wind_speed.merge(gust_df, on=_H3, how="left")
    merged["gust_factor"] = merged["gust_factor"].fillna(cfg.gust_factor_default)

    v_eff = merged["wind_speed_mps"].clip(lower=0.0).values * merged["gust_factor"].values
    denom = max(cfg.saturation_mps - cfg.release_threshold_mps, 1e-10)
    norm = np.clip((v_eff - cfg.release_threshold_mps) / denom, 0.0, 1.0)
    # Apply shear sensitivity (exponent)
    support = np.power(norm, max(cfg.shear_sensitivity, 1e-6))
    support = np.clip(support, clip.trigger_min, clip.trigger_max)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "shedding_wind_support": np.round(support, 4),
    })


def compute_wind_trigger_support(
    shedding_wind: pd.DataFrame,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Wind-trigger support ``= shedding_wind_support`` (pass-through + clip).

    A separate function exists so the contract/naming is symmetric with the
    other trigger builders and to leave room for future additions (e.g.,
    direction-based aerodynamic correction).
    """
    trig = shedding_wind["shedding_wind_support"].clip(
        lower=clip.trigger_min, upper=clip.trigger_max,
    ).round(4)
    out = shedding_wind[[_H3, _DATE]].copy()
    out["wind_trigger_support"] = trig.values
    return out
