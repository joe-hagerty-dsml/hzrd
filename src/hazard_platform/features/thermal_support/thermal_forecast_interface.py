"""Forecast forcing interface scaffold for thermal stress model."""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.features.thermal_support.config import ThermalForecastConfig

logger = logging.getLogger(__name__)


class ThermalForecastScaffold:
    """Generates placeholder forecast records for thermal forcing.

    Args:
        config: Forecast configuration.
    """

    def __init__(self, config: ThermalForecastConfig) -> None:
        self.config = config

    def generate_temperature_forecast(
        self, temp_df: pd.DataFrame, sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder temperature forecast."""
        return self._generate_forecast(
            temp_df,
            value_cols={"temperature_min_c": "forecast_temperature_min_c",
                        "temperature_max_c": "forecast_temperature_max_c",
                        "temperature_mean_c": "forecast_temperature_mean_c"},
            sample_fraction=sample_fraction,
        )

    def generate_radiation_forecast(
        self, rad_df: pd.DataFrame, sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder radiation forecast."""
        return self._generate_forecast(
            rad_df,
            value_cols={"radiation_wm2": "forecast_radiation_wm2"},
            sample_fraction=sample_fraction,
        )

    def generate_humidity_forecast(
        self, hum_df: pd.DataFrame, sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder humidity forecast."""
        return self._generate_forecast(
            hum_df,
            value_cols={"relative_humidity_mean_pct": "forecast_humidity_pct"},
            sample_fraction=sample_fraction,
        )

    def generate_vpd_forecast(
        self, vpd_df: pd.DataFrame, sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder VPD forecast."""
        return self._generate_forecast(
            vpd_df,
            value_cols={"vpd_kpa": "forecast_vpd_kpa"},
            sample_fraction=sample_fraction,
        )

    def _generate_forecast(
        self, obs_df: pd.DataFrame,
        value_cols: dict[str, str],
        sample_fraction: float,
    ) -> pd.DataFrame:
        """Generic forecast generator using persistence."""
        sample = obs_df.sample(frac=min(sample_fraction, 1.0), random_state=42)
        spatial_cols = [c for c in obs_df.columns if c.startswith("h3_") or c.startswith("centroid_") or c == "grid_cell_id"]

        records = []
        for _, row in sample.iterrows():
            date_val = row.get("date")
            if date_val is None:
                continue
            issue_time = pd.Timestamp(date_val)

            for horizon in self.config.horizons_hours:
                valid_time = issue_time + datetime.timedelta(hours=horizon)
                rec = {
                    "forecast_issue_time": issue_time,
                    "forecast_valid_time": valid_time,
                    "forecast_horizon_hours": horizon,
                }
                for src_col, dst_col in value_cols.items():
                    rec[dst_col] = row.get(src_col)
                for sc in spatial_cols:
                    if sc in row.index:
                        rec[sc] = row[sc]
                records.append(rec)

        logger.info("Generated %d thermal forecast records", len(records))
        return pd.DataFrame(records)
