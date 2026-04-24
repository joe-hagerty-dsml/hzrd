"""Rebound opportunity support builder (Section H, eq. 5).

``R_bnd(x,t) = f(R_rel, E_dyn, A_load)``

Captures the likelihood that a recently released accretion can initiate
dynamic oscillation under wind excitation while asymmetric loads persist.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseClippingConfig, ReboundOpportunityConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def compute_rebound_opportunity_support(
    recent_release: pd.DataFrame,
    dynamic_excitation: pd.DataFrame,
    asymmetric_loading: pd.DataFrame,
    cfg: ReboundOpportunityConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Compute the rebound opportunity support."""
    merged = (
        recent_release[[_H3, _DATE, "recent_release_support"]]
        .merge(dynamic_excitation[[_H3, _DATE, "dynamic_excitation_support"]],
                on=[_H3, _DATE], how="outer")
        .merge(asymmetric_loading[[_H3, _DATE, "asymmetric_loading_support"]],
                on=[_H3, _DATE], how="outer")
    )
    for c in ("recent_release_support", "dynamic_excitation_support",
               "asymmetric_loading_support"):
        merged[c] = merged[c].fillna(0.0).clip(0.0, 1.0)

    w_sum = max(
        cfg.w_recent_release + cfg.w_dynamic_excitation + cfg.w_asymmetric_loading,
        1e-10,
    )
    support = (
        cfg.w_recent_release / w_sum * merged["recent_release_support"].values
        + cfg.w_dynamic_excitation / w_sum
            * merged["dynamic_excitation_support"].values
        + cfg.w_asymmetric_loading / w_sum
            * merged["asymmetric_loading_support"].values
    )

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "rebound_opportunity_support": np.round(
            np.clip(support, clip.support_min, clip.support_max), 4,
        ),
    })
