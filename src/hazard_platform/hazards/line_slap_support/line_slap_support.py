"""Line slap probability + intensity support (Section 9).

``LS_prob = σ(scale * (LS_base - center))``
``LS_int  = LS_prob * h_load(I_state, S_state)``
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.hazards.line_slap_support.config import (
    LineSlapIntensityConfig, LineSlapProbabilityConfig,
)
from hazard_platform.hazards.line_slap_support import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def compute_line_slap_probability(
    baseline: pd.DataFrame,
    asymmetric_loading: pd.DataFrame,
    cfg: LineSlapProbabilityConfig,
) -> pd.DataFrame:
    """``LS_prob = A_asym * LS_base`` (Section 9).

    Gated on the asymmetric release, because a clash needs one. See
    :func:`kernels.line_slap_probability`.
    """
    merged = baseline.merge(
        asymmetric_loading[[_H3, _DATE, "asymmetric_loading_support"]],
        on=[_H3, _DATE], how="left",
    )
    base = merged["line_slap_baseline"].fillna(0.0).clip(0.0, 1.0).values
    asym = merged["asymmetric_loading_support"].fillna(0.0).values
    prob = kernels.line_slap_probability(base, asym)
    return pd.DataFrame({
        _H3: merged[_H3].values, _DATE: merged[_DATE].values,
        "line_slap_probability": np.clip(prob, 0.0, 1.0).round(4),
    })


def _pick_state_col(df: pd.DataFrame, *candidates: str) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def compute_line_slap_intensity(
    probability: pd.DataFrame,
    antecedent_ice: pd.DataFrame,
    antecedent_snow: pd.DataFrame,
    cfg: LineSlapIntensityConfig,
) -> pd.DataFrame:
    """``LS_int = LS_prob * h_load(I_state, S_state)`` (Section 9).

    Args:
        probability: DataFrame with ``line_slap_probability``.
        antecedent_ice: DataFrame with ``ice_hazard_index`` or ``icing_baseline``.
        antecedent_snow: DataFrame with ``snow_hazard_index`` or ``snow_baseline``.
        cfg: Intensity config.

    Returns:
        DataFrame with ``h3_index_res9, date, line_slap_intensity``.
    """
    ice_col = _pick_state_col(antecedent_ice, "ice_hazard_index", "icing_baseline")
    snow_col = _pick_state_col(antecedent_snow, "snow_hazard_index", "snow_baseline")
    if ice_col is None or snow_col is None:
        raise ValueError(
            "antecedent_ice/snow frames must carry a hazard or baseline column",
        )

    ice = antecedent_ice[[_H3, _DATE, ice_col]].rename(columns={ice_col: "_ice"})
    snow = antecedent_snow[[_H3, _DATE, snow_col]].rename(columns={snow_col: "_snow"})
    merged = probability.merge(ice, on=[_H3, _DATE], how="left").merge(
        snow, on=[_H3, _DATE], how="left",
    )
    merged["_ice"] = merged["_ice"].fillna(0.0).clip(lower=0.0)
    merged["_snow"] = merged["_snow"].fillna(0.0).clip(lower=0.0)

    # Combine ice + snow into a single load proxy
    combined = kernels.combine_states(
        merged["_ice"].values, merged["_snow"].values,
        cfg.ice_weight, cfg.snow_weight,
    )

    if cfg.load_normalization == "saturation":
        load_n = kernels.normalize_load_saturation(combined, cfg.load_saturation)
    elif cfg.load_normalization == "min_max":
        load_n = kernels.normalize_load_min_max(combined)
    else:
        raise ValueError(f"Unknown load_normalization: {cfg.load_normalization}")

    prob = merged["line_slap_probability"].fillna(0.0).values
    intensity = kernels.line_slap_intensity(prob, np.nan_to_num(load_n, nan=0.0))

    return pd.DataFrame({
        _H3: merged[_H3].values, _DATE: merged[_DATE].values,
        "line_slap_intensity": np.clip(intensity, 0.0, 1.0).round(4),
    })
