"""Wind excitation and directional variability builders (Section C).

Produces three bounded [0,1] support fields:

- ``ri_wind_direction_variability_support`` — rolling circular standard
  deviation of wind direction (normalized by π).
- ``ri_wind_excitation_support`` — weighted combination of wind speed,
  gust factor, and directional variability.
- ``ri_crosswind_support_proxy`` — a proxy for how often conditions favor
  a crosswind configuration (without knowing conductor orientation yet).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    CrosswindProxyConfig, DynamicReleaseClippingConfig, WindExcitationConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


# ───────────────────────────────────────────────────────────────────────────
# Rolling circular standard deviation
# ───────────────────────────────────────────────────────────────────────────


def _circular_std_rad(angles_deg: np.ndarray) -> float:
    """Return circular standard deviation in radians.

    Uses the Mardia formula ``σ = sqrt(-2 * ln(R))`` where ``R`` is the mean
    resultant length. Falls back to 0.0 when the sample is empty, and caps
    at π (maximum circular std).
    """
    valid = angles_deg[~np.isnan(angles_deg)]
    if len(valid) == 0:
        return 0.0
    rad = np.deg2rad(valid)
    c = float(np.mean(np.cos(rad)))
    s = float(np.mean(np.sin(rad)))
    r = float(np.hypot(c, s))
    if r >= 1.0 - 1e-10:
        return 0.0
    # cap at π
    return float(min(np.pi, np.sqrt(-2.0 * np.log(r + 1e-12))))


def compute_wind_direction_variability(
    wind_direction: pd.DataFrame,
    cfg: WindExcitationConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Rolling circular-std of wind direction normalized to [0,1].

    Args:
        wind_direction: DataFrame with ``h3_index_res9, date,
            wind_direction_deg``.
        cfg: Wind excitation config (for window size).
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, wind_direction_variability``.
    """
    df = wind_direction[[_H3, _DATE, "wind_direction_deg"]].copy()
    df = df.sort_values([_H3, _DATE]).reset_index(drop=True)

    window = max(int(cfg.variability_window_days), 1)
    rows: list[pd.DataFrame] = []
    for cell, g in df.groupby(_H3, sort=False):
        angles = g["wind_direction_deg"].values.astype(np.float64)
        n = len(angles)
        var_norm = np.full(n, np.nan)
        for i in range(n):
            start = max(0, i - window + 1)
            sigma = _circular_std_rad(angles[start:i + 1])
            # Normalize: circular std is in [0, π]; divide by π for [0,1]
            var_norm[i] = sigma / np.pi
        rows.append(pd.DataFrame({
            _H3: cell, _DATE: g[_DATE].values,
            "wind_direction_variability": np.round(
                np.clip(var_norm, clip.variability_min, clip.variability_max), 4,
            ),
        }))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ───────────────────────────────────────────────────────────────────────────
# Wind excitation
# ───────────────────────────────────────────────────────────────────────────


def compute_wind_excitation_support(
    wind_speed: pd.DataFrame,
    gust_factor: pd.DataFrame,
    variability: pd.DataFrame,
    cfg: WindExcitationConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Weighted combination of wind speed + gust + directional variability.

    ``E_wind(x,t) = w_s * speed_norm + w_g * gust_norm + w_v * variability``
    """
    gust = (gust_factor[[_H3, "gust_factor"]].drop_duplicates(subset=[_H3])
            if "gust_factor" in gust_factor.columns
            else pd.DataFrame({_H3: wind_speed[_H3].unique(),
                               "gust_factor": cfg.gust_factor_default}))
    merged = (
        wind_speed[[_H3, _DATE, "wind_speed_mps"]]
        .merge(gust, on=_H3, how="left")
        .merge(variability, on=[_H3, _DATE], how="left")
    )
    merged["gust_factor"] = merged["gust_factor"].fillna(cfg.gust_factor_default)

    denom = max(cfg.excitation_wind_saturation_mps - cfg.excitation_wind_threshold_mps,
                1e-10)
    speed_norm = np.clip(
        (merged["wind_speed_mps"].fillna(0.0).clip(lower=0.0).values
         - cfg.excitation_wind_threshold_mps) / denom, 0.0, 1.0,
    )
    # Normalize gust factor to [0,1] using [1.0, 2.5] as the typical range
    gust_norm = np.clip((merged["gust_factor"].values - 1.0) / 1.5, 0.0, 1.0)
    var = merged["wind_direction_variability"].fillna(0.0).clip(0.0, 1.0).values

    w_sum = max(cfg.w_speed + cfg.w_gust + cfg.w_variability, 1e-10)
    excitation = (
        cfg.w_speed / w_sum * speed_norm
        + cfg.w_gust / w_sum * gust_norm
        + cfg.w_variability / w_sum * var
    )
    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "wind_excitation_support": np.round(
            np.clip(excitation, clip.support_min, clip.support_max), 4,
        ),
    })


# ───────────────────────────────────────────────────────────────────────────
# Crosswind proxy
# ───────────────────────────────────────────────────────────────────────────


def compute_crosswind_proxy(
    wind_speed: pd.DataFrame,
    variability: pd.DataFrame,
    cfg: CrosswindProxyConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Cross-wind-support proxy.

    ``C_proxy(x,t) = w_v * variability + w_s * clipped_speed``

    The speed component is gated by ``min_speed_mps`` so that near-calm days
    don't inflate the crosswind proxy.
    """
    merged = wind_speed[[_H3, _DATE, "wind_speed_mps"]].merge(
        variability, on=[_H3, _DATE], how="left",
    )
    speed = merged["wind_speed_mps"].fillna(0.0).clip(lower=0.0).values
    active = speed >= cfg.min_speed_mps
    # Normalize speed by 15 m/s saturation (inside the typical mid-wind regime)
    speed_norm = np.where(active, np.clip(speed / 15.0, 0.0, 1.0), 0.0)
    var = merged["wind_direction_variability"].fillna(0.0).clip(0.0, 1.0).values

    w_sum = max(cfg.variability_weight + cfg.speed_weight, 1e-10)
    proxy = (cfg.variability_weight / w_sum * var
             + cfg.speed_weight / w_sum * speed_norm)
    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "crosswind_support_proxy": np.round(
            np.clip(proxy, clip.support_min, clip.support_max), 4,
        ),
    })
