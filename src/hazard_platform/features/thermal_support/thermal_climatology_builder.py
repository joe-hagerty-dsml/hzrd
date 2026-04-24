"""Climatology and baseline builders for thermal support."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.thermal_support.config import ThermalClimatologyConfig

logger = logging.getLogger(__name__)


class ThermalClimatologyBuilder:
    """Builds climatology tables for thermal support variables.

    Args:
        config: Climatology configuration.
    """

    def __init__(self, config: ThermalClimatologyConfig) -> None:
        self.config = config

    def build_temperature_climatology(
        self, temp_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build temperature climatology (mean Tmean, Tmin, Tmax, diurnal range).

        Args:
            temp_df: DataFrame with temperature_mean_c, temperature_min_c,
                temperature_max_c, diurnal_range_c columns.
            h3_col: H3 cell column.
            date_col: Date column.

        Returns:
            Climatology DataFrame.
        """
        logger.info("Building temperature climatology (%d records)", len(temp_df))
        df = temp_df.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month
        records = []

        for (cell, month), group in df.groupby([h3_col, "_month"]):
            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            row["mean_temperature_c"] = round(float(group["temperature_mean_c"].mean()), 2)
            row["mean_tmin_c"] = round(float(group["temperature_min_c"].mean()), 2)
            row["mean_tmax_c"] = round(float(group["temperature_max_c"].mean()), 2)
            if "diurnal_range_c" in group.columns:
                row["mean_diurnal_range_c"] = round(float(group["diurnal_range_c"].mean()), 2)
            else:
                row["mean_diurnal_range_c"] = round(row["mean_tmax_c"] - row["mean_tmin_c"], 2)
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
            row = {h3_col: cell, "period_type": "seasonal", "period_value": season}
            row["mean_temperature_c"] = round(float(group["temperature_mean_c"].mean()), 2)
            row["mean_tmin_c"] = round(float(group["temperature_min_c"].mean()), 2)
            row["mean_tmax_c"] = round(float(group["temperature_max_c"].mean()), 2)
            if "diurnal_range_c" in group.columns:
                row["mean_diurnal_range_c"] = round(float(group["diurnal_range_c"].mean()), 2)
            else:
                row["mean_diurnal_range_c"] = round(row["mean_tmax_c"] - row["mean_tmin_c"], 2)
            records.append(row)

        return pd.DataFrame(records)

    def build_temperature_percentiles(
        self, temp_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        value_col: str = "temperature_mean_c",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build temperature percentile table."""
        logger.info("Building temperature percentiles (%d records)", len(temp_df))
        df = temp_df.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month
        records = []

        for (cell, month), group in df.groupby([h3_col, "_month"]):
            vals = group[value_col].dropna()
            if len(vals) == 0:
                continue
            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            for p in self.config.percentiles:
                row[f"p{p}_tmean_c"] = round(float(np.percentile(vals, p)), 2)
            records.append(row)

        return pd.DataFrame(records)

    def build_heat_threshold_baseline(
        self, hot_df: pd.DataFrame, cdd_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build heat threshold baseline (hot day counts, CDD means)."""
        merged = hot_df.merge(cdd_df, on=[h3_col, date_col])
        merged["_month"] = pd.to_datetime(merged[date_col]).dt.month
        records = []

        for (cell, month), group in merged.groupby([h3_col, "_month"]):
            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            row["mean_hot_day_count"] = round(float(group["is_hot_day"].sum()) / max(1, len(group) / 30), 2)
            row["mean_extreme_hot_count"] = round(float(group["is_extreme_hot_day"].sum()) / max(1, len(group) / 30), 2)
            row["mean_cdd"] = round(float(group["cdd"].mean()), 2)
            records.append(row)

        return pd.DataFrame(records)

    def build_cold_threshold_baseline(
        self, freeze_df: pd.DataFrame, hdd_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build cold threshold baseline (freeze day counts, HDD means)."""
        merged = freeze_df.merge(hdd_df, on=[h3_col, date_col])
        merged["_month"] = pd.to_datetime(merged[date_col]).dt.month
        records = []

        for (cell, month), group in merged.groupby([h3_col, "_month"]):
            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            row["mean_freeze_day_count"] = round(float(group["is_freeze_day"].sum()) / max(1, len(group) / 30), 2)
            row["mean_hard_freeze_count"] = round(float(group["is_hard_freeze_day"].sum()) / max(1, len(group) / 30), 2)
            row["mean_hdd"] = round(float(group["hdd"].mean()), 2)
            records.append(row)

        return pd.DataFrame(records)

    def build_thermal_cycle_climatology(
        self, cycle_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Build thermal cycle climatology (freeze-thaw counts, diurnal range)."""
        df = cycle_df.copy()
        df["_month"] = pd.to_datetime(df[date_col]).dt.month
        records = []

        for (cell, month), group in df.groupby([h3_col, "_month"]):
            row: dict = {h3_col: cell, "period_type": "monthly", "period_value": f"{month:02d}"}
            row["mean_freeze_thaw_cycles"] = round(float(group["freeze_thaw_cycle"].sum()) / max(1, len(group) / 30), 2)
            row["mean_diurnal_range_c"] = round(float(group["diurnal_range_c"].mean()), 2)
            records.append(row)

        return pd.DataFrame(records)
