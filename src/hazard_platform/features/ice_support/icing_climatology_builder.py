"""Climatology and baseline builders for icing support."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.ice_support.config import IcingClimatologyConfig

logger = logging.getLogger(__name__)


class IcingClimatologyBuilder:
    """Builds climatology tables for icing support variables."""

    def __init__(self, config: IcingClimatologyConfig) -> None:
        self.config = config

    def build_icing_climatology(
        self, baseline_df: pd.DataFrame, freeze_df: pd.DataFrame, nf_precip_df: pd.DataFrame,
        h3_col: str = "h3_index_res9", date_col: str = "date",
    ) -> pd.DataFrame:
        """Build icing climatology (mean baseline, freeze days, icing precip)."""
        merged = baseline_df[[h3_col, date_col, "icing_baseline_index"]].merge(
            freeze_df[[h3_col, date_col, "near_freezing_flag"]], on=[h3_col, date_col],
        ).merge(
            nf_precip_df[[h3_col, date_col, "near_freezing_precip_mm"]], on=[h3_col, date_col],
        )
        merged["_month"] = pd.to_datetime(merged[date_col]).dt.month
        records = []
        for (cell, month), g in merged.groupby([h3_col, "_month"]):
            records.append({
                h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}",
                "mean_icing_baseline": round(float(g["icing_baseline_index"].mean()), 4),
                "mean_freezing_days": round(float(g["near_freezing_flag"].sum()) / max(1, len(g) / 30), 2),
                "mean_icing_precip_mm": round(float(g["near_freezing_precip_mm"].mean()), 3),
            })
        return pd.DataFrame(records)

    def build_icing_percentiles(
        self, baseline_df: pd.DataFrame,
        h3_col: str = "h3_index_res9", date_col: str = "date",
    ) -> pd.DataFrame:
        """Build icing baseline percentile table."""
        df = baseline_df.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month
        records = []
        for (cell, month), g in df.groupby([h3_col, "_month"]):
            vals = g["icing_baseline_index"].dropna()
            if len(vals) == 0:
                continue
            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            for p in self.config.percentiles:
                row[f"p{p}_icing_baseline"] = round(float(np.percentile(vals, p)), 4)
            records.append(row)
        return pd.DataFrame(records)

    def build_freezing_baseline(
        self, freeze_df: pd.DataFrame, nf_precip_df: pd.DataFrame,
        h3_col: str = "h3_index_res9", date_col: str = "date",
    ) -> pd.DataFrame:
        """Build freezing baseline climatology."""
        merged = freeze_df[[h3_col, date_col, "freezing_opportunity"]].merge(
            nf_precip_df[[h3_col, date_col, "near_freezing_precip_mm"]], on=[h3_col, date_col],
        )
        merged["_month"] = pd.to_datetime(merged[date_col]).dt.month
        records = []
        for (cell, month), g in merged.groupby([h3_col, "_month"]):
            records.append({
                h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}",
                "mean_freeze_opportunity": round(float(g["freezing_opportunity"].mean()), 4),
                "mean_near_freeze_precip_mm": round(float(g["near_freezing_precip_mm"].mean()), 3),
            })
        return pd.DataFrame(records)
