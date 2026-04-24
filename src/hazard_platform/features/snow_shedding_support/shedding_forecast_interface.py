"""Forecast forcing interface scaffold for snow shedding support.

Generates schema-valid persistence-based forecast records for the four
forcings that drive shedding: temperature, radiation, humidity, and wind.
Horizons and issue frequency are config-driven.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    SheddingForecastConfig,
)

logger = logging.getLogger(__name__)


class SheddingForecastScaffold:
    """Persistence-based forecast scaffold for shedding forcings.

    Args:
        config: Forecast config with horizons and sampling fraction.
    """

    def __init__(self, config: SheddingForecastConfig) -> None:
        self.config = config

    def _generate(
        self,
        obs_df: pd.DataFrame,
        value_cols: dict[str, str],
    ) -> pd.DataFrame:
        """Generate forecast records from observations.

        Args:
            obs_df: Source observation DataFrame (daily, per cell).
            value_cols: Mapping from observed column name to forecast column
                name (e.g. ``{"temperature_mean_c": "forecast_temperature_mean_c"}``).

        Returns:
            DataFrame with ``h3_*``, ``forecast_issue_time``,
            ``forecast_valid_time``, ``forecast_horizon_hours``, and the
            mapped forecast columns.
        """
        if len(obs_df) == 0:
            return pd.DataFrame()
        sample = obs_df.sample(frac=min(self.config.sample_fraction, 1.0),
                               random_state=42)
        spatial_cols = [c for c in obs_df.columns
                        if c.startswith("h3_") or c.startswith("centroid_")
                        or c == "grid_cell_id"]
        records = []
        for _, row in sample.iterrows():
            date_val = row.get("date")
            if date_val is None:
                continue
            issue = pd.Timestamp(date_val)
            for h in self.config.horizons_hours:
                rec = {
                    "forecast_issue_time": issue,
                    "forecast_valid_time": issue + datetime.timedelta(hours=h),
                    "forecast_horizon_hours": h,
                }
                for src, dst in value_cols.items():
                    rec[dst] = row.get(src)
                for sc in spatial_cols:
                    if sc in row.index:
                        rec[sc] = row[sc]
                records.append(rec)
        logger.info("Generated %d shedding forecast records", len(records))
        return pd.DataFrame(records)

    def generate_temperature_forecast(self, temp_df: pd.DataFrame) -> pd.DataFrame:
        """Temperature forecast. Source columns: temperature_min/max/mean_c."""
        return self._generate(temp_df, {
            "temperature_min_c": "forecast_temperature_min_c",
            "temperature_max_c": "forecast_temperature_max_c",
            "temperature_mean_c": "forecast_temperature_mean_c",
        })

    def generate_radiation_forecast(self, rad_df: pd.DataFrame) -> pd.DataFrame:
        """Radiation forecast. Source column: radiation_wm2."""
        return self._generate(rad_df, {
            "radiation_wm2": "forecast_radiation_wm2",
        })

    def generate_humidity_forecast(self, hum_df: pd.DataFrame) -> pd.DataFrame:
        """Humidity forecast. Source column: relative_humidity_mean_pct."""
        return self._generate(hum_df, {
            "relative_humidity_mean_pct": "forecast_relative_humidity_pct",
        })

    def generate_wind_forecast(self, wind_df: pd.DataFrame) -> pd.DataFrame:
        """Wind forecast. Source columns: wind_speed_mps, wind_direction_deg."""
        return self._generate(wind_df, {
            "wind_speed_mps": "forecast_wind_speed_mps",
            "wind_direction_deg": "forecast_wind_direction_deg",
        })
