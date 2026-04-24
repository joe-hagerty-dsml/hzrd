"""Precipitation climatology and baseline support builder."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.soil_support.config import SoilClimatologyConfig

logger = logging.getLogger(__name__)


class PrecipitationClimatologyBuilder:
    """Builds precipitation climatology per H3 cell.

    Computes monthly and seasonal mean precipitation and percentiles.

    Args:
        config: Climatology configuration.
    """

    def __init__(self, config: SoilClimatologyConfig) -> None:
        self.config = config

    def build(
        self,
        precip_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        precip_col: str = "precipitation_mm",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build precipitation climatology from daily observations.

        Args:
            precip_df: Precipitation DataFrame.
            h3_col: H3 index column.
            precip_col: Precipitation column.
            date_col: Date column.

        Returns:
            DataFrame with climatology records per cell and period.
        """
        logger.info("Building precipitation climatology (%d records)", len(precip_df))

        df = precip_df.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month

        spatial_cols = [c for c in df.columns if c.startswith("h3_") or c.startswith("centroid_")]
        records = []

        # Monthly
        for (cell, month), group in df.groupby([h3_col, "_month"]):
            vals = group[precip_col].dropna()
            if len(vals) == 0:
                continue

            row = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row["mean_precip_mm"] = round(float(vals.mean()), 2)
            for p in self.config.percentiles:
                row[f"p{p}_precip_mm"] = round(float(np.percentile(vals, p)), 2)
            records.append(row)

        # Seasonal
        month_to_season = {}
        for name, months in self.config.seasons.items():
            for m in months:
                month_to_season[m] = name
        df["_season"] = df["_month"].map(month_to_season)

        for (cell, season), group in df.groupby([h3_col, "_season"]):
            if pd.isna(season):
                continue
            vals = group[precip_col].dropna()
            if len(vals) == 0:
                continue

            row = {h3_col: cell, "period_type": "seasonal", "period_value": season}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row["mean_precip_mm"] = round(float(vals.mean()), 2)
            for p in self.config.percentiles:
                row[f"p{p}_precip_mm"] = round(float(np.percentile(vals, p)), 2)
            records.append(row)

        return pd.DataFrame(records)
