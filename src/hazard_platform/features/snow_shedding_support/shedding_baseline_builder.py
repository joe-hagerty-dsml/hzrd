"""Shedding favorability baseline builder.

Combines the five precursor supports (T / R / V triggers + load instability
+ retention loss) into the baseline [0,1] shedding favorability score that
the downstream Snow Shedding Support Model will consume.

This is the *precursor* baseline — the final shedding state is NOT computed
in this section.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    SheddingBaselineConfig, SheddingClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_shedding_favorability_baseline(
    temperature_trigger: pd.DataFrame,
    radiation_trigger: pd.DataFrame,
    wind_trigger: pd.DataFrame,
    load_instability: pd.DataFrame,
    retention_loss: pd.DataFrame,
    cfg: SheddingBaselineConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Compute the shedding favorability baseline support.

    ``Shed_base = sigmoid(scale * (z - center))``
    where ``z`` is a weighted sum of the five precursor supports.

    Args:
        temperature_trigger: DataFrame with ``temperature_trigger_support``.
        radiation_trigger: DataFrame with ``radiation_trigger_support``.
        wind_trigger: DataFrame with ``wind_trigger_support``.
        load_instability: DataFrame with ``load_instability_support``.
        retention_loss: DataFrame with ``retention_loss_support``.
        cfg: Shedding baseline config with weights and sigmoid params.
        clip: Clipping bounds.

    Returns:
        DataFrame with
        ``h3_index_res9, date, shedding_favorability_baseline``.
    """
    # Sequential join on (h3, date) — inner join so only cell-days that have
    # all five supports are in the output.
    merged = (
        temperature_trigger.merge(radiation_trigger, on=[_H3, _DATE])
        .merge(wind_trigger, on=[_H3, _DATE])
        .merge(load_instability, on=[_H3, _DATE])
        .merge(retention_loss, on=[_H3, _DATE])
    )

    w_sum = (
        cfg.w_temperature_trigger + cfg.w_radiation_trigger
        + cfg.w_wind_trigger + cfg.w_load_instability + cfg.w_retention_loss
    )
    w_sum = max(w_sum, 1e-10)

    z = (
        cfg.w_temperature_trigger / w_sum * merged["temperature_trigger_support"].fillna(0.0)
        + cfg.w_radiation_trigger / w_sum * merged["radiation_trigger_support"].fillna(0.0)
        + cfg.w_wind_trigger / w_sum * merged["wind_trigger_support"].fillna(0.0)
        + cfg.w_load_instability / w_sum * merged["load_instability_support"].fillna(0.0)
        + cfg.w_retention_loss / w_sum * merged["retention_loss_support"].fillna(0.0)
    ).values

    # NO SQUASH. ``z`` is a weighted mean of quantities already clipped to
    # [0, 1] over weights that sum to 1, so it is bounded by construction
    # and the sigmoid bounded nothing - while putting a FLOOR under it:
    # ``sigma(5*(0 - 0.5))`` is 0.0759, so a bare conductor with no trigger
    # of any kind read 7.6 % favorability, which the probability chain then
    # carried forward.
    #
    # THIS IS THE LIVE BASELINE. The hazard layer has a second one in
    # ``hazards.snow_shedding.shedding_baseline``, and its ``recompute``
    # defaults to FALSE - so it passes this value straight through and its
    # own weights and squash never run. Removing the squash there, as an
    # earlier commit did, changed nothing; this is where it had to come out.
    support = np.clip(z, clip.baseline_min, clip.baseline_max)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "shedding_favorability_baseline": np.round(support, 4),
    })
