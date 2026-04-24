"""Climatology builders for snow support."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

from hazard_platform.features.snow_support.config import SnowClimatologyConfig

logger = logging.getLogger(__name__)


class SnowClimatologyBuilder:
    def __init__(self, config: SnowClimatologyConfig) -> None:
        self.config = config

    def build_snow_climatology(
        self, baseline_df: pd.DataFrame, wet_precip_df: pd.DataFrame,
        h3_col: str = "h3_index_res9", date_col: str = "date",
    ) -> pd.DataFrame:
        merged = baseline_df[[h3_col, date_col, "radial_snow_baseline"]].merge(
            wet_precip_df[[h3_col, date_col, "wet_snow_precip_mm"]], on=[h3_col, date_col])
        merged["_month"] = pd.to_datetime(merged[date_col]).dt.month
        recs = []
        for (cell, month), g in merged.groupby([h3_col, "_month"]):
            recs.append({h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}",
                         "mean_radial_baseline": round(float(g["radial_snow_baseline"].mean()), 4),
                         "mean_wet_snow_precip_mm": round(float(g["wet_snow_precip_mm"].mean()), 3)})
        return pd.DataFrame(recs)

    def build_snow_percentiles(
        self, baseline_df: pd.DataFrame,
        h3_col: str = "h3_index_res9", date_col: str = "date",
    ) -> pd.DataFrame:
        df = baseline_df.copy(); df["_month"] = pd.to_datetime(df[date_col]).dt.month
        recs = []
        for (cell, month), g in df.groupby([h3_col, "_month"]):
            vals = g["radial_snow_baseline"].dropna()
            if len(vals) == 0: continue
            row = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            for p in self.config.percentiles:
                row[f"p{p}_radial_baseline"] = round(float(np.percentile(vals, p)), 4)
            recs.append(row)
        return pd.DataFrame(recs)
