"""Line slap baseline favorability (Section 8).

Two paths:

* **Default** (``recompute=False``): pass-through — use the 5G
  ``line_slap_favorability_baseline_support`` value directly.
* **Recompute** (``recompute=True``): rebuild the baseline from the five
  refined triggers using the model's own weights + sigmoid config.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.hazards.line_slap_support.config import LineSlapBaselineConfig
from hazard_platform.hazards.line_slap_support import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def compute_line_slap_baseline(
    precursor_baseline: pd.DataFrame | None,
    recent_release: pd.DataFrame,
    release_transition: pd.DataFrame,
    asymmetric_loading: pd.DataFrame,
    dynamic_excitation: pd.DataFrame,
    rebound_opportunity: pd.DataFrame,
    cfg: LineSlapBaselineConfig,
) -> pd.DataFrame:
    """Produce the baseline line slap favorability support.

    Returns:
        DataFrame with ``h3_index_res9, date, line_slap_baseline``.
    """
    if not cfg.recompute:
        if precursor_baseline is None:
            raise ValueError("precursor_baseline required when recompute=False")
        df = precursor_baseline[[_H3, _DATE,
                                  "line_slap_favorability_baseline"]].copy()
        df = df.rename(columns={
            "line_slap_favorability_baseline": "line_slap_baseline",
        })
        df["line_slap_baseline"] = df["line_slap_baseline"].clip(0.0, 1.0).round(4)
        return df

    # Recompute path
    merged = (
        recent_release.merge(release_transition, on=[_H3, _DATE], how="outer")
        .merge(asymmetric_loading, on=[_H3, _DATE], how="outer")
        .merge(dynamic_excitation, on=[_H3, _DATE], how="outer")
        .merge(rebound_opportunity, on=[_H3, _DATE], how="outer")
    )
    for c in ("recent_release_support", "release_transition_support",
               "asymmetric_loading_support", "dynamic_excitation_support",
               "rebound_opportunity_support"):
        merged[c] = merged[c].fillna(0.0).clip(0.0, 1.0)

    w = np.array([cfg.a1_recent_release, cfg.a2_release_transition,
                  cfg.a3_asymmetric_loading, cfg.a4_dynamic_excitation,
                  cfg.a5_rebound_opportunity], dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-10)
    z = (
        w[0] * merged["recent_release_support"].values
        + w[1] * merged["release_transition_support"].values
        + w[2] * merged["asymmetric_loading_support"].values
        + w[3] * merged["dynamic_excitation_support"].values
        + w[4] * merged["rebound_opportunity_support"].values
    )
    # NO SQUASH: ``z`` is a weighted mean of five quantities already clipped
    # to [0, 1], so it is bounded by construction and the sigmoid only cost
    # the zero - sigma(6*(0-0.5)) = 0.0474 on a bare, still conductor.
    baseline = z
    return pd.DataFrame({
        _H3: merged[_H3].values, _DATE: merged[_DATE].values,
        "line_slap_baseline": np.clip(baseline, 0.0, 1.0).round(4),
    })
