"""Recent release support builder (Section H, eq. 1).

``R_rel(x,t) = f(recent_shedding_intensity, recent_state_change)``

A [0,1] support that rises when recent shedding has occurred and/or the
antecedent ice/snow state has materially dropped.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseClippingConfig, RecentReleaseConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


def _rolling_max_per_cell(
    df: pd.DataFrame, col: str, window: int,
) -> pd.DataFrame:
    """Per-cell rolling max. First (window-1) rows fall back to the raw value."""
    out = df[[_H3, _DATE, col]].copy().sort_values([_H3, _DATE])
    out[col] = out.groupby(_H3)[col].transform(
        lambda s: s.rolling(window, min_periods=1).max(),
    )
    return out


def compute_recent_release_support(
    shedding_state: pd.DataFrame,
    antecedent_ice: pd.DataFrame | None,
    antecedent_snow: pd.DataFrame | None,
    cfg: RecentReleaseConfig,
    clip: DynamicReleaseClippingConfig,
) -> pd.DataFrame:
    """Compute the recent-release support.

    Args:
        shedding_state: DataFrame with ``h3_index_res9, date,
            shedding_probability, shedding_intensity`` (5F output OR mock).
        antecedent_ice: Optional DataFrame with ``ice_hazard_index`` or
            ``icing_baseline``. Used to compute a per-cell state-change
            term via daily first differences; pass ``None`` when unavailable.
        antecedent_snow: Optional DataFrame with ``snow_hazard_index`` or
            ``snow_baseline``.
        cfg: Recent release config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, recent_release_support``.
    """
    window = max(cfg.window_days, 1)

    # 1. Rolling-max of shedding intensity over window days
    shed_intensity = _rolling_max_per_cell(
        shedding_state[[_H3, _DATE, "shedding_intensity"]], "shedding_intensity",
        window,
    )
    shed_intensity = shed_intensity.rename(
        columns={"shedding_intensity": "_shed_intensity_rollmax"},
    )

    # 2. State-change: max(0, state_{t-1} - state_t) averaged across ice+snow
    def _state_drop(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
        sub = df[[_H3, _DATE, value_col]].copy().sort_values([_H3, _DATE])
        sub["_drop"] = sub.groupby(_H3)[value_col].diff().fillna(0.0)
        sub["_drop"] = (-sub["_drop"]).clip(lower=0.0)
        sub["_drop_rollmax"] = sub.groupby(_H3)["_drop"].transform(
            lambda s: s.rolling(window, min_periods=1).max(),
        )
        return sub[[_H3, _DATE, "_drop_rollmax"]]

    drops: list[pd.DataFrame] = []
    if antecedent_ice is not None:
        ice_col = ("ice_hazard_index" if "ice_hazard_index" in antecedent_ice.columns
                   else "icing_baseline")
        if ice_col in antecedent_ice.columns:
            drops.append(_state_drop(antecedent_ice, ice_col))
    if antecedent_snow is not None:
        snow_col = ("snow_hazard_index" if "snow_hazard_index" in antecedent_snow.columns
                    else "snow_baseline")
        if snow_col in antecedent_snow.columns:
            drops.append(_state_drop(antecedent_snow, snow_col))

    if drops:
        # Average across whatever we have
        combined = drops[0]
        for i, d in enumerate(drops[1:], start=1):
            combined = combined.merge(
                d.rename(columns={"_drop_rollmax": f"_drop_rollmax_{i}"}),
                on=[_H3, _DATE], how="outer",
            )
        drop_cols = [c for c in combined.columns if c.startswith("_drop_rollmax")]
        combined["_state_change"] = combined[drop_cols].mean(axis=1).fillna(0.0)
        state_change = combined[[_H3, _DATE, "_state_change"]]
    else:
        # No antecedent data — state_change is zero but table is still produced
        state_change = shed_intensity[[_H3, _DATE]].copy()
        state_change["_state_change"] = 0.0

    merged = shed_intensity.merge(state_change, on=[_H3, _DATE], how="outer")
    merged["_shed_intensity_rollmax"] = merged["_shed_intensity_rollmax"].fillna(0.0)
    merged["_state_change"] = merged["_state_change"].fillna(0.0)

    w_sum = max(cfg.intensity_weight + cfg.state_change_weight, 1e-10)
    support = (
        cfg.intensity_weight / w_sum * merged["_shed_intensity_rollmax"].values
        + cfg.state_change_weight / w_sum * merged["_state_change"].values
    )

    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "recent_release_support": np.round(
            np.clip(support, clip.support_min, clip.support_max), 4,
        ),
    })
