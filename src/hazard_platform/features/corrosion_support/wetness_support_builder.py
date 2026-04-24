"""Wetness support builder for atmospheric corrosion.

Computes time-of-wetness support and related wetness state variables
from humidity, precipitation, and temperature forcing.

Section I mathematical definitions:
- TOW_support(x,t) = f(humidity(x,t), precipitation(x,t), temperature(x,t))
- TOW is the fraction of time the surface is wet enough for
  electrochemical corrosion to proceed.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    CorrosionClippingConfig,
    WetnessThresholdConfig,
)

logger = logging.getLogger(__name__)


def compute_time_of_wetness(
    humidity_mean_pct: pd.Series,
    humidity_max_pct: pd.Series,
    precipitation_mm: pd.Series,
    temperature_mean_c: pd.Series,
    wetness_cfg: WetnessThresholdConfig,
    clipping: CorrosionClippingConfig,
) -> pd.Series:
    """Compute time-of-wetness fraction for each record.

    TOW is estimated as a weighted combination of:
    - Humidity contribution: fraction above wet threshold
    - Precipitation contribution: presence of measurable rainfall
    - Temperature contribution: penalty below freezing (no liquid water)

    TOW = w_hum * hum_score + w_precip * precip_score + w_temp * temp_score

    Args:
        humidity_mean_pct: Mean daily relative humidity (%).
        humidity_max_pct: Max daily relative humidity (%).
        precipitation_mm: Daily precipitation (mm).
        temperature_mean_c: Mean daily temperature (C).
        wetness_cfg: Wetness threshold configuration.
        clipping: Clipping bounds.

    Returns:
        Time-of-wetness fraction [0, 1].
    """
    wet_thresh = wetness_cfg.humidity_wet_threshold_pct

    # Humidity score: fraction of how far above the dry threshold
    hum_score = np.clip(
        (humidity_mean_pct - wetness_cfg.humidity_dry_threshold_pct)
        / (wet_thresh - wetness_cfg.humidity_dry_threshold_pct + 1e-10),
        0, 1,
    )

    # Boost when max humidity exceeds wet threshold (likely dew/fog)
    dew_boost = np.where(humidity_max_pct >= wet_thresh, 0.15, 0.0)

    # Precipitation score
    precip_score = np.where(
        precipitation_mm >= wetness_cfg.precipitation_wet_threshold_mm,
        np.clip(precipitation_mm / 10.0, 0, 0.3),
        0.0,
    )

    # Temperature penalty: below freezing reduces liquid wetness
    temp_penalty = np.where(temperature_mean_c < 0, 0.5, 1.0)

    tow = (0.6 * hum_score + dew_boost + precip_score) * temp_penalty
    tow = pd.Series(tow, index=humidity_mean_pct.index)
    return tow.clip(clipping.tow_min, clipping.tow_max).round(4)


def classify_tow(
    tow_fraction: pd.Series,
    mappings: ChemistryMappingsConfig,
) -> pd.Series:
    """Classify time-of-wetness fraction into TOW classes.

    Args:
        tow_fraction: TOW fraction values [0, 1].
        mappings: Chemistry mapping configuration.

    Returns:
        Series of TOW class labels (tau1..tau5).
    """
    result = pd.Series("tau1", index=tow_fraction.index)
    for cls, (lo, hi) in sorted(
        mappings.tow_class.items(),
        key=lambda x: x[1][0],
    ):
        mask = (tow_fraction >= lo) & (tow_fraction < hi)
        result[mask] = cls
    # Above highest threshold
    max_lo = max(v[0] for v in mappings.tow_class.values())
    result[tow_fraction >= max_lo] = max(
        mappings.tow_class.keys(),
        key=lambda k: mappings.tow_class[k][0],
    )
    return result


def compute_wet_state(
    humidity_mean_pct: pd.Series,
    precipitation_mm: pd.Series,
    wetness_cfg: WetnessThresholdConfig,
) -> pd.Series:
    """Determine binary wet/dry state for each record.

    A cell-day is "wet" if:
    - humidity exceeds the wet threshold, OR
    - measurable precipitation occurs

    Args:
        humidity_mean_pct: Mean daily relative humidity (%).
        precipitation_mm: Daily precipitation (mm).
        wetness_cfg: Wetness threshold configuration.

    Returns:
        Boolean series: True = wet, False = dry.
    """
    wet = (
        (humidity_mean_pct >= wetness_cfg.humidity_wet_threshold_pct)
        | (precipitation_mm >= wetness_cfg.precipitation_wet_threshold_mm)
    )
    return wet
