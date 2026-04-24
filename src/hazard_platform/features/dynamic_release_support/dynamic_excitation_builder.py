"""Dynamic excitation support builder (Section H, eq. 4).

``E_dyn(x,t) = f(wind_speed, gust_factor, directional_variability)``

Thin wrapper around ``compute_wind_excitation_support`` using the dynamic
excitation config (separate weights + thresholds).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicExcitationConfig, DynamicReleaseClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_dynamic_excitation_support(
    wind_speed: pd.DataFrame,
    gust_factor: pd.DataFrame,
    variability: pd.DataFrame,
    cfg: DynamicExcitationConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Dynamic excitation support.

    Args:
        wind_speed: DataFrame with ``wind_speed_mps``.
        gust_factor: DataFrame with ``gust_factor`` (cell-level, static).
        variability: Output of ``compute_wind_direction_variability``.
        cfg: Dynamic excitation config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, dynamic_excitation_support``.
    """
    gust = (gust_factor[[_H3, "gust_factor"]].drop_duplicates(subset=[_H3])
            if "gust_factor" in gust_factor.columns
            else pd.DataFrame({_H3: wind_speed[_H3].unique(),
                               "gust_factor": 1.4}))
    merged = (
        wind_speed[[_H3, _DATE, "wind_speed_mps"]]
        .merge(gust, on=_H3, how="left")
        .merge(variability, on=[_H3, _DATE], how="left")
    )
    merged["gust_factor"] = merged["gust_factor"].fillna(1.4)
    merged["wind_direction_variability"] = (
        merged["wind_direction_variability"].fillna(0.0).clip(0.0, 1.0)
    )

    denom = max(cfg.saturation_mps - cfg.threshold_mps, 1e-10)
    speed_norm = np.clip(
        (merged["wind_speed_mps"].fillna(0.0).clip(lower=0.0).values
         - cfg.threshold_mps) / denom, 0.0, 1.0,
    )
    gust_norm = np.clip((merged["gust_factor"].values - 1.0) / 1.5, 0.0, 1.0)
    var = merged["wind_direction_variability"].values

    w_sum = max(cfg.w_speed + cfg.w_gust + cfg.w_variability, 1e-10)
    support = (
        cfg.w_speed / w_sum * speed_norm
        + cfg.w_gust / w_sum * gust_norm
        + cfg.w_variability / w_sum * var
    )

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "dynamic_excitation_support": np.round(
            np.clip(support, clip.support_min, clip.support_max), 4,
        ),
    })
