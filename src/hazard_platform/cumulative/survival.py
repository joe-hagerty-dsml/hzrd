"""Survival-analysis layer on top of the cumulative hazard.

Treats the running-sum cumulative hazard ``H(t)`` as the analog of the
standard reliability cumulative hazard function. From it we derive:

- **Survival function**          S(t) = exp(-H(t) / τ)
- **Failure probability**        F(t) = 1 - S(t)
- **Time-to-threshold**          first day H(t) > threshold per cell

The scale ``τ`` is the H accumulation that corresponds to one "lifetime"
(i.e. F = 1 - 1/e ≈ 63 %). A bigger ``τ`` means H accumulates slower
relative to the asset's lifetime; a smaller τ means the hazard "spends"
the asset faster.

These outputs are decision-grade: ``time_to_threshold`` is the canonical
"when will this fail" map; ``failure_probability_at`` is the canonical
"probability this hex has reached a critical state by day t" map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SurvivalConfig:
    """Settings for survival/failure-probability calculations."""

    #: τ — cumulative-hazard scale that corresponds to one "lifetime".
    survival_scale: float = 30.0
    #: Threshold on the cumulative hazard total used by ``time_to_threshold``.
    threshold: float = 10.0


def survival_function(H: np.ndarray, scale: float) -> np.ndarray:
    """S(t) = exp(-H/τ); element-wise."""
    if scale <= 0:
        raise ValueError(f"survival scale must be positive; got {scale}")
    return np.exp(-np.asarray(H, dtype=np.float64) / float(scale))


def failure_probability(H: np.ndarray, scale: float) -> np.ndarray:
    """F(t) = 1 - exp(-H/τ); element-wise."""
    return 1.0 - survival_function(H, scale)


def append_survival(
    gold: pd.DataFrame,
    *,
    hazard_col: str,
    cumulative_total_col: str | None = None,
    config: SurvivalConfig | None = None,
) -> pd.DataFrame:
    """Append survival + failure-probability columns to ``gold``."""
    cfg = config or SurvivalConfig()
    cum_col = cumulative_total_col or f"{hazard_col}_cumulative_total"
    if cum_col not in gold.columns:
        raise KeyError(
            f"cumulative-total column {cum_col!r} not on gold; "
            "did you call accumulate_hazard first?"
        )
    H = gold[cum_col].to_numpy(dtype=np.float64)
    out = gold.copy()
    out[f"{hazard_col}_survival"] = survival_function(H, cfg.survival_scale)
    out[f"{hazard_col}_failure_probability"] = failure_probability(H, cfg.survival_scale)
    return out


def time_to_threshold(
    gold: pd.DataFrame,
    *,
    hazard_col: str,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    cumulative_total_col: str | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Per-cell first day the cumulative-total crosses ``threshold``.

    Returns a frame with ``cell_col``, ``threshold``, ``time_to_threshold_days``
    (days from start of record, NaN if never reached), and ``crossing_date``.
    """
    cum_col = cumulative_total_col or f"{hazard_col}_cumulative_total"
    if cum_col not in gold.columns:
        raise KeyError(f"{cum_col!r} not on gold; call accumulate_hazard first")
    thr = float(threshold if threshold is not None else SurvivalConfig().threshold)

    rows = []
    for cell, sub in gold.sort_values(date_col).groupby(cell_col, sort=False):
        H = sub[cum_col].to_numpy(dtype=np.float64)
        dates = pd.to_datetime(sub[date_col])
        idx = np.argmax(H >= thr) if (H >= thr).any() else -1
        if idx < 0:
            rows.append({
                cell_col: cell, "threshold": thr,
                "time_to_threshold_days": float("nan"),
                "crossing_date": pd.NaT,
            })
        else:
            t0 = dates.iloc[0]
            rows.append({
                cell_col: cell, "threshold": thr,
                "time_to_threshold_days": float((dates.iloc[idx] - t0).days),
                "crossing_date": dates.iloc[idx],
            })
    return pd.DataFrame(rows)
