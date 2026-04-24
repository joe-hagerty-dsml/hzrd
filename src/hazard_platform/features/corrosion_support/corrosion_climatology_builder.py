"""Climatology and baseline support builders for atmospheric corrosion.

Computes monthly and seasonal climatology for chloride loading,
sulfur loading, wetness (TOW), and corrosion potential baseline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.corrosion_support.config import CorrosionClimatologyConfig

logger = logging.getLogger(__name__)


class CorrosionClimatologyBuilder:
    """Builds climatology tables for corrosion support variables.

    Computes monthly and seasonal mean and percentile statistics
    per H3 cell for a given variable.

    Args:
        config: Climatology configuration.
    """

    def __init__(self, config: CorrosionClimatologyConfig) -> None:
        self.config = config

    def build_chloride_climatology(
        self,
        chloride_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        value_col: str = "chloride_loading_index",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build chloride loading climatology.

        Args:
            chloride_df: Chloride loading DataFrame.
            h3_col: H3 index column.
            value_col: Value column.
            date_col: Date column.

        Returns:
            Climatology DataFrame with percentiles per cell and period.
        """
        return self._build_climatology(
            chloride_df, h3_col, value_col, date_col, prefix="chloride_loading",
        )

    def build_sulfur_climatology(
        self,
        sulfur_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        value_col: str = "sulfur_loading_index",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build sulfur loading climatology.

        Args:
            sulfur_df: Sulfur loading DataFrame.
            h3_col: H3 index column.
            value_col: Value column.
            date_col: Date column.

        Returns:
            Climatology DataFrame.
        """
        return self._build_climatology(
            sulfur_df, h3_col, value_col, date_col, prefix="sulfur_loading",
        )

    def build_wetness_climatology(
        self,
        wetness_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        tow_col: str = "tow_fraction",
        cycle_col: str = "wet_dry_cycle_count_30d",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build wetness climatology combining TOW and wet-dry cycles.

        Args:
            wetness_df: Wetness DataFrame with both TOW and cycle columns.
            h3_col: H3 index column.
            tow_col: TOW fraction column.
            cycle_col: Wet-dry cycle count column.
            date_col: Date column.

        Returns:
            Climatology DataFrame.
        """
        logger.info("Building wetness climatology (%d records)", len(wetness_df))

        df = wetness_df.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month

        spatial_cols = [c for c in df.columns if c.startswith("h3_") or c.startswith("centroid_")]
        records = []

        # Monthly
        for (cell, month), group in df.groupby([h3_col, "_month"]):
            tow_vals = group[tow_col].dropna()
            cycle_vals = group[cycle_col].dropna() if cycle_col in group.columns else pd.Series(dtype=float)
            if len(tow_vals) == 0:
                continue

            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row["mean_tow_fraction"] = round(float(tow_vals.mean()), 4)
            row["p50_tow_fraction"] = round(float(np.percentile(tow_vals, 50)), 4)
            row["p90_tow_fraction"] = round(float(np.percentile(tow_vals, 90)), 4)
            row["mean_wet_dry_cycles"] = round(float(cycle_vals.mean()), 2) if len(cycle_vals) > 0 else 0.0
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
            tow_vals = group[tow_col].dropna()
            cycle_vals = group[cycle_col].dropna() if cycle_col in group.columns else pd.Series(dtype=float)
            if len(tow_vals) == 0:
                continue

            row = {h3_col: cell, "period_type": "seasonal", "period_value": season}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row["mean_tow_fraction"] = round(float(tow_vals.mean()), 4)
            row["p50_tow_fraction"] = round(float(np.percentile(tow_vals, 50)), 4)
            row["p90_tow_fraction"] = round(float(np.percentile(tow_vals, 90)), 4)
            row["mean_wet_dry_cycles"] = round(float(cycle_vals.mean()), 2) if len(cycle_vals) > 0 else 0.0
            records.append(row)

        return pd.DataFrame(records)

    def build_corrosion_percentiles(
        self,
        baseline_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        value_col: str = "corrosion_baseline_index",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build corrosion potential baseline percentiles.

        Args:
            baseline_df: Corrosion baseline DataFrame.
            h3_col: H3 index column.
            value_col: Value column.
            date_col: Date column.

        Returns:
            Climatology DataFrame.
        """
        return self._build_climatology(
            baseline_df, h3_col, value_col, date_col, prefix="corrosion_baseline",
        )

    def _build_climatology(
        self,
        df_in: pd.DataFrame,
        h3_col: str,
        value_col: str,
        date_col: str,
        prefix: str,
    ) -> pd.DataFrame:
        """Generic climatology builder.

        Args:
            df_in: Input DataFrame.
            h3_col: H3 index column.
            value_col: Value column.
            date_col: Date column.
            prefix: Column name prefix for output.

        Returns:
            Climatology DataFrame.
        """
        logger.info("Building %s climatology (%d records)", prefix, len(df_in))

        df = df_in.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month
        spatial_cols = [c for c in df.columns if c.startswith("h3_") or c.startswith("centroid_")]

        records = []

        # Monthly
        for (cell, month), group in df.groupby([h3_col, "_month"]):
            vals = group[value_col].dropna()
            if len(vals) == 0:
                continue

            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row[f"mean_{prefix}"] = round(float(vals.mean()), 4)
            for p in self.config.percentiles:
                row[f"p{p}_{prefix}"] = round(float(np.percentile(vals, p)), 4)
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
            vals = group[value_col].dropna()
            if len(vals) == 0:
                continue

            row = {h3_col: cell, "period_type": "seasonal", "period_value": season}
            for sc in spatial_cols:
                if sc != h3_col and sc in group.columns:
                    row[sc] = group[sc].iloc[0]

            row[f"mean_{prefix}"] = round(float(vals.mean()), 4)
            for p in self.config.percentiles:
                row[f"p{p}_{prefix}"] = round(float(np.percentile(vals, p)), 4)
            records.append(row)

        return pd.DataFrame(records)
