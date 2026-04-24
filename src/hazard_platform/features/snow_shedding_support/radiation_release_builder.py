"""Radiation-driven surface warming and release support builders.

Captures radiation-driven surface warming potential and solar-release
likelihood, gated by temperature so radiation alone doesn't trigger release
at deep cold.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    RadiationReleaseConfig, SheddingClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_surface_warming_support(
    radiation: pd.DataFrame,
    mean_temp: pd.DataFrame,
    cfg: RadiationReleaseConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Compute a [0,1] surface-warming support score from radiation + T.

    ``S_warm(x,t) = norm(radiation) * gate(T_mean)``

    Where the temperature gate is a sigmoid centered at ``temperature_gate_c``.

    Args:
        radiation: Harmonized daily radiation (``radiation_wm2``).
        mean_temp: Harmonized daily mean temperature (``temperature_mean_c``).
        cfg: Radiation release config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, surface_warming_support``.
    """
    merged = radiation.merge(mean_temp, on=[_H3, _DATE])

    rad = merged["radiation_wm2"].clip(lower=0.0).values
    denom = max(cfg.saturation_wm2 - cfg.release_threshold_wm2, 1e-10)
    rad_norm = np.clip((rad - cfg.release_threshold_wm2) / denom, 0.0, 1.0)

    # Temperature gate: sigmoid — ~1 well above gate, ~0 well below
    t = merged["temperature_mean_c"].values
    z = (t - cfg.temperature_gate_c) / max(cfg.temperature_gate_sigma_c, 1e-10)
    gate = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    support = np.clip(rad_norm * gate, clip.trigger_min, clip.trigger_max)
    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "surface_warming_support": np.round(support, 4),
    })


def compute_solar_release_support(
    surface_warming: pd.DataFrame,
    above_freezing: pd.DataFrame,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Solar-release likelihood: surface warming amplified by above-freezing.

    Intended to represent the case where radiant heating drives release only
    once the surface is warm enough to melt bonds — above-freezing acts as a
    multiplicative amplifier with a soft floor (0.3) to preserve some
    contribution even when T is below freezing but radiation is very strong.

    Returns DataFrame with ``h3_index_res9, date, solar_release_support``.
    """
    merged = surface_warming.merge(
        above_freezing[[_H3, _DATE, "above_freezing_margin_c"]], on=[_H3, _DATE],
    )
    # Amplifier grows smoothly from 0.3 to 1.0 as margin grows from 0C to 5C
    margin = merged["above_freezing_margin_c"].clip(lower=0.0).values
    amplifier = 0.3 + 0.7 * np.clip(margin / 5.0, 0.0, 1.0)
    support = np.clip(merged["surface_warming_support"].values * amplifier,
                      clip.trigger_min, clip.trigger_max)
    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "solar_release_support": np.round(support, 4),
    })


def compute_radiation_trigger_support(
    surface_warming: pd.DataFrame,
    solar_release: pd.DataFrame,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Aggregate the two radiation supports into a unified trigger.

    ``R_trig(x,t) = 0.4 * S_warm + 0.6 * S_solar_release``

    Returns DataFrame with ``h3_index_res9, date, radiation_trigger_support``.
    """
    merged = surface_warming.merge(solar_release, on=[_H3, _DATE])
    trig = (
        0.4 * merged["surface_warming_support"].values
        + 0.6 * merged["solar_release_support"].values
    )
    trig = np.clip(trig, clip.trigger_min, clip.trigger_max)
    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "radiation_trigger_support": np.round(trig, 4),
    })
