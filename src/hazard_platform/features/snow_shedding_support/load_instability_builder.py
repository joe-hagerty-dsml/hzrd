"""Load instability support builder.

Computes a [0,1] load-instability support from the antecedent radial snow
state, antecedent load, and antecedent persistence — representing the
structural likelihood of the accumulated snow mass losing adhesion under
its own weight / fatigue, before any trigger forcing is applied.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    LoadInstabilityConfig, SheddingClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_load_instability_support(
    radial_snow_baseline: pd.DataFrame,
    antecedent_snow_load: pd.DataFrame,
    cfg: LoadInstabilityConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Compute a [0,1] load-instability support per cell-day.

    ``L_inst(x,t) = w_state*norm(baseline) + w_load*norm(load)
                    + w_pers*norm(persistence)``

    Args:
        radial_snow_baseline: DataFrame with ``radial_snow_baseline`` (0–1).
        antecedent_snow_load: DataFrame with
            ``antecedent_snow_load_kg_m2, antecedent_persistence_days``.
        cfg: Load instability config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, load_instability_support``.
    """
    # Merge on space+time. Load table carries both load & persistence.
    if "antecedent_persistence_days" in radial_snow_baseline.columns:
        left = radial_snow_baseline[[_H3, _DATE, "radial_snow_baseline",
                                     "antecedent_persistence_days"]]
        merged = left.merge(
            antecedent_snow_load[[_H3, _DATE, "antecedent_snow_load_kg_m2"]],
            on=[_H3, _DATE], how="left",
        )
    else:
        merged = radial_snow_baseline[[_H3, _DATE, "radial_snow_baseline"]].merge(
            antecedent_snow_load[[_H3, _DATE,
                                  "antecedent_snow_load_kg_m2",
                                  "antecedent_persistence_days"]],
            on=[_H3, _DATE], how="left",
        )

    baseline = merged["radial_snow_baseline"].fillna(0.0).clip(0.0, 1.0).values
    load = merged["antecedent_snow_load_kg_m2"].fillna(0.0).clip(lower=0.0).values
    persistence = merged["antecedent_persistence_days"].fillna(0).clip(lower=0).values

    # Normalize load with a soft saturation
    denom = max(cfg.saturation_load_kg_m2 - cfg.critical_load_kg_m2, 1e-10)
    load_norm = np.clip((load - cfg.critical_load_kg_m2) / denom, 0.0, 1.0)
    # Add a soft baseline component so values below critical still contribute
    load_soft = 0.5 * np.clip(load / max(cfg.critical_load_kg_m2, 1e-10), 0.0, 1.0)
    load_component = np.clip(0.5 * load_norm + 0.5 * load_soft, 0.0, 1.0)

    # Persistence normalized over 14 days (config-driven max via clip)
    persistence_norm = np.clip(persistence / 14.0, 0.0, 1.0)

    # Renormalize weights defensively
    w_sum = cfg.state_weight + cfg.load_weight + cfg.persistence_weight
    w_sum = max(w_sum, 1e-10)
    support = (
        cfg.state_weight / w_sum * baseline
        + cfg.load_weight / w_sum * load_component
        + cfg.persistence_weight / w_sum * persistence_norm
    )
    support = np.clip(support, clip.baseline_min, clip.baseline_max)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "load_instability_support": np.round(support, 4),
    })
