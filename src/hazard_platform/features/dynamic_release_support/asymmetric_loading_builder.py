"""Asymmetric loading support builder (Section H, eq. 3).

``A_load(x,t) = f(ice_state, snow_state, release_transition, heterogeneity_proxy)``

Strong when ice and snow are simultaneously present AND their relative
magnitudes differ materially (heterogeneity), AND a recent release
transition amplifies the asymmetry.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    AsymmetricLoadingConfig, DynamicReleaseClippingConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def _pick(df: pd.DataFrame, *candidates: str) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def compute_asymmetric_loading_support(
    antecedent_ice: pd.DataFrame,
    antecedent_snow: pd.DataFrame,
    release_transition: pd.DataFrame,
    cfg: AsymmetricLoadingConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Compute the asymmetric-loading support.

    Args:
        antecedent_ice: DataFrame with ``ice_hazard_index`` or
            ``icing_baseline``.
        antecedent_snow: DataFrame with ``snow_hazard_index`` or
            ``snow_baseline``.
        release_transition: Output of
            :func:`compute_release_transition_support`.
        cfg: Asymmetric loading config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, asymmetric_loading_support``.
    """
    ice_col = _pick(antecedent_ice, "ice_hazard_index", "icing_baseline")
    snow_col = _pick(antecedent_snow, "snow_hazard_index", "snow_baseline")
    if ice_col is None or snow_col is None:
        raise ValueError(
            "antecedent_ice/snow frames must carry a hazard or baseline column",
        )

    ice = antecedent_ice[[_H3, _DATE, ice_col]].rename(
        columns={ice_col: "_ice"})
    snow = antecedent_snow[[_H3, _DATE, snow_col]].rename(
        columns={snow_col: "_snow"})

    merged = ice.merge(snow, on=[_H3, _DATE], how="outer").merge(
        release_transition[[_H3, _DATE, "release_transition_support"]],
        on=[_H3, _DATE], how="left",
    )
    merged["_ice"] = merged["_ice"].fillna(0.0).clip(0.0, 1.0)
    merged["_snow"] = merged["_snow"].fillna(0.0).clip(0.0, 1.0)
    merged["release_transition_support"] = (
        merged["release_transition_support"].fillna(0.0).clip(0.0, 1.0)
    )

    # Mixed presence: geometric mean of ice and snow states (zero if either is zero)
    mixed = np.sqrt(np.maximum(merged["_ice"].values * merged["_snow"].values, 0.0))

    # Heterogeneity: |ice - snow| / (ice + snow) — 0 when equal, 1 when only one
    total = merged["_ice"].values + merged["_snow"].values
    diff = np.abs(merged["_ice"].values - merged["_snow"].values)
    heterogeneity = np.where(total > 1e-6, diff / (total + 1e-10), 0.0)

    release = merged["release_transition_support"].values

    w_sum = max(
        cfg.w_mixed_presence + cfg.w_heterogeneity + cfg.w_release_transition,
        1e-10,
    )
    support = (
        cfg.w_mixed_presence / w_sum * mixed
        + cfg.w_heterogeneity / w_sum * heterogeneity
        + cfg.w_release_transition / w_sum * release
    )

    # Floor: if combined state is tiny, call it zero
    support = np.where(total < cfg.state_floor, 0.0, support)

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "asymmetric_loading_support": np.round(
            np.clip(support, clip.support_min, clip.support_max), 4,
        ),
    })
