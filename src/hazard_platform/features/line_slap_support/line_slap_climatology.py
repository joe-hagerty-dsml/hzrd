"""Climatology + anomaly builders for the line slap support model (Section 11).

Per-cell monthly climatology + anomaly + normalized anomaly + percentile
rank of the line slap baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.line_slap_support.config import ClimatologyConfig
from hazard_platform.features.line_slap_support import kernels

_H3 = "h3_index_res9"
_DATE = "date"


def compute_climatology_and_anomaly(
    baseline: pd.DataFrame, cfg: ClimatologyConfig,
) -> pd.DataFrame:
    """Compute per-cell anomaly + percentile rank of the LS baseline.

    Args:
        baseline: DataFrame with ``h3_index_res9, date, line_slap_baseline``.
        cfg: Climatology config.

    Returns:
        DataFrame with
        ``h3_index_res9, date, line_slap_anomaly, line_slap_percentile``.
    """
    df = baseline.copy()
    df[_DATE] = pd.to_datetime(df[_DATE])
    df["_month"] = df[_DATE].dt.month.astype(np.int32)

    out_rows: list[pd.DataFrame] = []
    for cell, g in df.groupby(_H3, sort=False):
        vals = g["line_slap_baseline"].values.astype(np.float64)
        months = g["_month"].values.astype(np.int32)
        clim_mean = kernels.monthly_climatology(vals, months)
        clim_std = kernels.monthly_climatology_std(
            vals, months, min_obs=cfg.min_obs_for_std,
        )
        anom = kernels.anomaly(vals, months, clim_mean)
        _ = kernels.normalized_anomaly(anom, months, clim_std)
        pct = kernels.empirical_percentile_rank(vals)

        out_rows.append(pd.DataFrame({
            _H3: cell,
            _DATE: g[_DATE].dt.date.values,
            "line_slap_anomaly": np.round(anom, 6),
            "line_slap_percentile": np.round(pct, 2),
        }))

    if not out_rows:
        return pd.DataFrame(columns=[_H3, _DATE,
                                     "line_slap_anomaly", "line_slap_percentile"])
    return pd.concat(out_rows, ignore_index=True)
