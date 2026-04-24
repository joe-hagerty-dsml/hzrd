"""Retention-loss support builder.

Captures the weakening of snow adhesion under warming + drying + radiative
loading. Takes temperature-trigger, radiation-trigger, and humidity as
inputs and produces a [0,1] retention-loss support suitable for feeding the
shedding favorability baseline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    RetentionLossConfig, SheddingClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_snow_wetness_retention(
    humidity: pd.DataFrame,
    mean_temp: pd.DataFrame,
    cfg: RetentionLossConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Compute a [0,1] snow wetness retention score.

    Higher RH at near-freezing temperatures => better retention.
    Distinct from ``compute_retention_loss_support`` — this quantifies how
    well snow holds water; its complement drives the retention-loss support.

    Returns DataFrame with ``h3_index_res9, date, snow_wetness_retention``.
    """
    merged = humidity.merge(mean_temp, on=[_H3, _DATE])
    rh = merged["relative_humidity_mean_pct"].fillna(
        cfg.humidity_ref_pct).clip(0.0, 100.0).values
    t = merged["temperature_mean_c"].fillna(0.0).values

    hum_score = np.clip((rh - cfg.humidity_ref_pct) /
                         max(100.0 - cfg.humidity_ref_pct, 1e-10), 0.0, 1.0)
    # Temperature bell centered at 0C (wettest snow near freezing)
    temp_score = np.exp(-0.5 * (t / max(cfg.humidity_sigma_pct / 3.0, 1e-10)) ** 2)
    retention = np.clip(hum_score * temp_score, clip.trigger_min, clip.trigger_max)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "snow_wetness_retention": np.round(retention, 4),
    })


def compute_retention_loss_support(
    temperature_trigger: pd.DataFrame,
    radiation_trigger: pd.DataFrame,
    humidity: pd.DataFrame,
    cfg: RetentionLossConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Compute retention-loss support from the three driving factors.

    ``Ret_loss(x,t) = w_T * T_trig + w_R * R_trig + w_H * (1 - RH_norm)``

    Humidity is transformed to a dryness indicator (``1 - RH_norm``) so that
    lower humidity => higher retention loss.

    Args:
        temperature_trigger: DataFrame with ``temperature_trigger_support``.
        radiation_trigger: DataFrame with ``radiation_trigger_support``.
        humidity: DataFrame with ``relative_humidity_mean_pct``.
        cfg: Retention loss config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, retention_loss_support``.
    """
    merged = (
        temperature_trigger.merge(radiation_trigger, on=[_H3, _DATE])
        .merge(humidity[[_H3, _DATE, "relative_humidity_mean_pct"]], on=[_H3, _DATE])
    )

    t_trig = merged["temperature_trigger_support"].fillna(0.0).values
    r_trig = merged["radiation_trigger_support"].fillna(0.0).values
    rh = merged["relative_humidity_mean_pct"].fillna(cfg.humidity_ref_pct).values

    # Dryness signal: below ref_pct → positive loss contribution
    dryness = np.clip(
        (cfg.humidity_ref_pct - rh) / max(cfg.humidity_ref_pct, 1e-10),
        0.0, 1.0,
    )

    w_sum = cfg.w_temperature + cfg.w_radiation + cfg.w_humidity
    w_sum = max(w_sum, 1e-10)
    support = (
        cfg.w_temperature / w_sum * t_trig
        + cfg.w_radiation / w_sum * r_trig
        + cfg.w_humidity / w_sum * dryness
    )
    support = np.clip(support, clip.trigger_min, clip.trigger_max)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "retention_loss_support": np.round(support, 4),
    })
