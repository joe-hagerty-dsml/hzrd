"""Line slap favorability baseline builder (Section H, eq. 6).

``LS_base(x,t) = σ(weighted_mix of R_rel, R_tr, A_load, E_dyn, R_bnd)``

Precursor baseline ONLY — the final Snow/Ice Dynamic Release and Line Slap
Support Model is built downstream on top of this.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseClippingConfig, LineSlapBaselineConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def compute_line_slap_favorability_baseline(
    recent_release: pd.DataFrame,
    release_transition: pd.DataFrame,
    asymmetric_loading: pd.DataFrame,
    dynamic_excitation: pd.DataFrame,
    rebound_opportunity: pd.DataFrame,
    cfg: LineSlapBaselineConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Compute the baseline line-slap favorability precursor.

    Weights are renormalized internally so they sum to 1; the weighted
    mix is passed through a sigmoid for smooth bounded output.
    """
    merged = (
        recent_release[[_H3, _DATE, "recent_release_support"]]
        .merge(release_transition[[_H3, _DATE, "release_transition_support"]],
                on=[_H3, _DATE], how="outer")
        .merge(asymmetric_loading[[_H3, _DATE, "asymmetric_loading_support"]],
                on=[_H3, _DATE], how="outer")
        .merge(dynamic_excitation[[_H3, _DATE, "dynamic_excitation_support"]],
                on=[_H3, _DATE], how="outer")
        .merge(rebound_opportunity[[_H3, _DATE, "rebound_opportunity_support"]],
                on=[_H3, _DATE], how="outer")
    )
    for c in ("recent_release_support", "release_transition_support",
               "asymmetric_loading_support", "dynamic_excitation_support",
               "rebound_opportunity_support"):
        merged[c] = merged[c].fillna(0.0).clip(0.0, 1.0)

    w = np.array([
        cfg.w_recent_release, cfg.w_release_transition,
        cfg.w_asymmetric_loading, cfg.w_dynamic_excitation,
        cfg.w_rebound_opportunity,
    ], dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-10)

    z = (
        w[0] * merged["recent_release_support"].values
        + w[1] * merged["release_transition_support"].values
        + w[2] * merged["asymmetric_loading_support"].values
        + w[3] * merged["dynamic_excitation_support"].values
        + w[4] * merged["rebound_opportunity_support"].values
    )
    baseline = _sigmoid(cfg.sigmoid_scale * (z - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "line_slap_favorability_baseline": np.round(
            np.clip(baseline, clip.baseline_min, clip.baseline_max), 4,
        ),
    })
