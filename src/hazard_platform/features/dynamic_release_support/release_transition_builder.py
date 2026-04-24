"""Release-transition support builders.

Two outputs:

1. ``ri_dynamic_release_temperature_support`` (Section D) — combines the
   5E temperature transition supports, emphasizing above-freezing regimes.
2. ``ri_release_transition_support`` (Section H, eq. 2) — combines
   temperature transition, freezing exit, and shedding support into a
   single [0,1] release-window likelihood.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseClippingConfig, DynamicReleaseTemperatureConfig,
    ReleaseTransitionConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def compute_dynamic_release_temperature_support(
    temperature_transition: pd.DataFrame,
    above_freezing: pd.DataFrame,
    freezing_exit: pd.DataFrame,
    cfg: DynamicReleaseTemperatureConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Dynamic-release temperature support.

    Args:
        temperature_transition: 5E table with ``transition_magnitude``.
        above_freezing: 5E table with ``above_freezing_flag,
            above_freezing_margin_c``.
        freezing_exit: 5E table with ``wet_band_exit_support``.
        cfg: Temperature config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date,
        dynamic_release_temperature_support``.
    """
    merged = (
        temperature_transition[[_H3, _DATE, "transition_magnitude"]]
        .merge(above_freezing[[_H3, _DATE, "above_freezing_flag",
                                "above_freezing_margin_c"]],
                on=[_H3, _DATE])
        .merge(freezing_exit[[_H3, _DATE, "wet_band_exit_support"]],
                on=[_H3, _DATE])
    )

    afm = merged["above_freezing_margin_c"].fillna(0.0).clip(lower=0.0).values
    # Gentle sigmoid: margin 0C → 0, ~3C → 0.73, 5C → ~0.88
    afm_support = _sigmoid((afm - 1.5) * 1.0)

    w_sum = max(
        cfg.w_transition_magnitude + cfg.w_above_freezing + cfg.w_freezing_exit,
        1e-10,
    )
    support = (
        cfg.w_transition_magnitude / w_sum
            * merged["transition_magnitude"].fillna(0.0).clip(0.0, 1.0).values
        + cfg.w_above_freezing / w_sum * afm_support
        + cfg.w_freezing_exit / w_sum
            * merged["wet_band_exit_support"].fillna(0.0).clip(0.0, 1.0).values
    )

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "dynamic_release_temperature_support": np.round(
            np.clip(support, clip.support_min, clip.support_max), 4,
        ),
    })


def compute_release_transition_support(
    temperature_transition: pd.DataFrame,
    freezing_exit: pd.DataFrame,
    shedding_state: pd.DataFrame,
    cfg: ReleaseTransitionConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Release transition support (Section H, eq. 2).

    ``R_tr(x,t) = σ(scale * (weighted_mix − center))``

    Weighted mix combines temperature transition magnitude, wet-band exit
    support, and shedding probability/intensity.

    Args:
        temperature_transition: 5E ``transition_magnitude`` source.
        freezing_exit: 5E ``wet_band_exit_support`` source.
        shedding_state: 5F table with ``shedding_probability`` (or mock
            equivalent).
        cfg: Release transition config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, release_transition_support``.
    """
    shed_col = (
        "shedding_probability" if "shedding_probability" in shedding_state.columns
        else "snow_shedding_support_index"
    )
    merged = (
        temperature_transition[[_H3, _DATE, "transition_magnitude"]]
        .merge(freezing_exit[[_H3, _DATE, "wet_band_exit_support"]],
                on=[_H3, _DATE])
        .merge(shedding_state[[_H3, _DATE, shed_col]], on=[_H3, _DATE], how="left")
    )
    merged[shed_col] = merged[shed_col].fillna(0.0).clip(0.0, 1.0)

    w_sum = max(
        cfg.w_temperature_transition + cfg.w_freezing_exit
        + cfg.w_shedding_support, 1e-10,
    )
    z = (
        cfg.w_temperature_transition / w_sum
            * merged["transition_magnitude"].fillna(0.0).clip(0.0, 1.0).values
        + cfg.w_freezing_exit / w_sum
            * merged["wet_band_exit_support"].fillna(0.0).clip(0.0, 1.0).values
        + cfg.w_shedding_support / w_sum * merged[shed_col].values
    )
    support = _sigmoid(cfg.sigmoid_scale * (z - cfg.sigmoid_center))

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "release_transition_support": np.round(
            np.clip(support, clip.support_min, clip.support_max), 4,
        ),
    })
