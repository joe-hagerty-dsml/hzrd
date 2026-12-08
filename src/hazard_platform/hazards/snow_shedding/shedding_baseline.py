"""Shedding baseline favorability (Section 8).

The precursor framework produces ``shedding_favorability_baseline`` via a
5-component sigmoid. This module has two paths:

* **Default** (``recompute=False``): pass-through — use the precursor value.
* **Recompute** (``recompute=True``): build the baseline here from the five
  refined trigger values using the model's own weights and sigmoid config.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.hazards.snow_shedding.config import SheddingBaselineConfig
from hazard_platform.hazards.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def compute_shedding_baseline(
    precursor_baseline: pd.DataFrame | None,
    temperature_trigger: pd.DataFrame,
    radiation_trigger: pd.DataFrame,
    wind_trigger: pd.DataFrame,
    load_instability: pd.DataFrame,
    retention_loss: pd.DataFrame,
    cfg: SheddingBaselineConfig,
) -> pd.DataFrame:
    """Produce the baseline shedding favorability support.

    Args:
        precursor_baseline: Precursor ``shedding_favorability_baseline_support``
            table. Required when ``cfg.recompute`` is False.
        temperature_trigger: Refined temperature trigger (``temperature_trigger``).
        radiation_trigger: Refined radiation trigger.
        wind_trigger: Refined wind trigger.
        load_instability: Refined load instability.
        retention_loss: Refined retention loss.
        cfg: Baseline config.

    Returns:
        DataFrame with ``h3_index_res9, date, shedding_baseline``.
    """
    if not cfg.recompute:
        if precursor_baseline is None:
            raise ValueError(
                "precursor_baseline required when cfg.recompute=False",
            )
        df = precursor_baseline[[_H3, _DATE,
                                  "shedding_favorability_baseline"]].copy()
        df = df.rename(columns={
            "shedding_favorability_baseline": "shedding_baseline",
        })
        df["shedding_baseline"] = df["shedding_baseline"].clip(0.0, 1.0).round(4)
        return df

    # Recompute path: weighted sum → sigmoid
    merged = (
        temperature_trigger.merge(radiation_trigger, on=[_H3, _DATE])
        .merge(wind_trigger, on=[_H3, _DATE])
        .merge(load_instability, on=[_H3, _DATE])
        .merge(retention_loss, on=[_H3, _DATE])
    )

    w = np.array([cfg.a1_temperature, cfg.a2_radiation, cfg.a3_wind,
                  cfg.a4_load_instability, cfg.a5_retention_loss],
                 dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-10)

    z = (
        w[0] * merged["temperature_trigger"].fillna(0.0).values
        + w[1] * merged["radiation_trigger"].fillna(0.0).values
        + w[2] * merged["wind_trigger"].fillna(0.0).values
        + w[3] * merged["load_instability"].fillna(0.0).values
        + w[4] * merged["retention_loss"].fillna(0.0).values
    )
    # NO SQUASH. ``z`` is a weighted mean of five quantities already
    # clipped to [0, 1] with weights normalised to sum to 1, so it is in
    # [0, 1] by construction and the sigmoid bounded nothing - while
    # costing the zero: at z=0 it returned sigma(5*(0-0.5)) = 0.0759, which
    # the probability chain then turned into a 7.3 % chance of shedding
    # snow off a bare conductor. Removed for the reason eec7f5b removed
    # three others.
    shed_base = z
    return pd.DataFrame({
        _H3: merged[_H3].values,
        _DATE: merged[_DATE].values,
        "shedding_baseline": np.clip(shed_base, 0.0, 1.0).round(4),
    })
