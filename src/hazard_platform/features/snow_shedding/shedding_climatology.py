"""Climatology and anomaly builders (Section 11).

Per-cell monthly climatology of the baseline, per-cell anomaly, normalized
anomaly, and empirical percentile rank. All operate on numpy arrays per
cell; the orchestrator broadcasts these cell-by-cell.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding.config import ClimatologyConfig
from hazard_platform.features.snow_shedding import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def compute_climatology_and_anomaly(
    baseline: pd.DataFrame,
    cfg: ClimatologyConfig,
) -> pd.DataFrame:
    """Compute per-cell monthly climatology + anomaly + percentile rank.

    Args:
        baseline: DataFrame with ``h3_index_res9, date, shedding_baseline``.
        cfg: Climatology config.

    Returns:
        DataFrame with
        ``h3_index_res9, date, shedding_anomaly, shedding_percentile``.
    """
    df = baseline.copy()
    df[_DATE] = pd.to_datetime(df[_DATE])
    df["_month"] = df[_DATE].dt.month.astype(np.int32)

    out_rows: list[pd.DataFrame] = []
    for cell, g in df.groupby(_H3, sort=False):
        vals = g["shedding_baseline"].values.astype(np.float64)
        months = g["_month"].values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(vals, months)
        clim_std = kernels.monthly_climatology_std(vals, months,
                                                    min_obs=cfg.min_obs_for_std)
        anom = kernels.anomaly(vals, months, clim_mean)
        _ = kernels.normalized_anomaly(anom, months, clim_std)  # available if downstream wants it
        pct = kernels.empirical_percentile_rank(vals)

        out_rows.append(pd.DataFrame({
            _H3: cell,
            _DATE: g[_DATE].dt.date.values,
            "shedding_anomaly": np.round(anom, 6),
            "shedding_percentile": np.round(pct, 2),
        }))

    if not out_rows:
        return pd.DataFrame(columns=[_H3, _DATE, "shedding_anomaly",
                                     "shedding_percentile"])
    return pd.concat(out_rows, ignore_index=True)
