"""Shedding probability and intensity support (Section 9).

* ``Shed_prob(x,t) = G_presence(x,t) * Shed_base(x,t)``
* ``Shed_int(x,t)  = Shed_prob(x,t) * L_snow_norm(x,t)``

Section 9 is explicit that *intensity* is NOT a claim about physical mass
released — it is a bounded support quantity for downstream asset models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.hazards.snow_shedding.config import (
    SheddingIntensityConfig, SheddingProbabilityConfig,
)
from hazard_platform.hazards.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def compute_shedding_probability(
    baseline: pd.DataFrame,
    antecedent_load: pd.DataFrame,
    cfg: SheddingProbabilityConfig,
) -> pd.DataFrame:
    """``Shed_prob = G_presence * Shed_base`` (Section 9).

    Gated on the antecedent load, because a release needs something to
    release. See :func:`kernels.shedding_probability` for the measurement
    that forced this.
    """
    merged = baseline.merge(
        antecedent_load[[_H3, _DATE, "antecedent_snow_load_kg_m2"]],
        on=[_H3, _DATE], how="left",
    )
    base = merged["shedding_baseline"].fillna(0.0).clip(0.0, 1.0).values
    gate = kernels.load_presence_gate(
        merged["antecedent_snow_load_kg_m2"].fillna(0.0).values,
        presence_load_kg_m2=cfg.presence_load_kg_m2,
    )
    prob = kernels.shedding_probability(base, gate)
    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "shedding_probability": np.clip(prob, 0.0, 1.0).round(4),
    })


def compute_shedding_intensity(
    probability: pd.DataFrame,
    antecedent_load: pd.DataFrame,
    cfg: SheddingIntensityConfig,
) -> pd.DataFrame:
    """``Shed_int = Shed_prob * L_snow_norm`` (Section 9).

    Args:
        probability: DataFrame with ``shedding_probability``.
        antecedent_load: DataFrame with ``antecedent_snow_load_kg_m2``.
        cfg: Intensity config. Chooses normalization method.
    """
    merged = probability.merge(
        antecedent_load[[_H3, _DATE, "antecedent_snow_load_kg_m2"]],
        on=[_H3, _DATE], how="left",
    )
    load = merged["antecedent_snow_load_kg_m2"].fillna(0.0).clip(lower=0.0).values

    if cfg.load_normalization == "saturation":
        load_n = kernels.normalize_load_saturation(load, cfg.load_saturation_kg_m2)
    elif cfg.load_normalization == "min_max":
        load_n = kernels.normalize_load_min_max(load)
    else:
        raise ValueError(f"Unknown load_normalization: {cfg.load_normalization}")

    prob = merged["shedding_probability"].fillna(0.0).values
    intensity = kernels.shedding_intensity(prob, np.nan_to_num(load_n, nan=0.0))
    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "shedding_intensity": np.clip(intensity, 0.0, 1.0).round(4),
    })
