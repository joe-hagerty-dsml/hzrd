"""Forecast forcing interface scaffold for the dynamic-release framework.

Reuses the ``forecast.ri_*`` contracts owned by Section 5E
(``forecast_ri_temperature``, ``forecast_ri_radiation``, ``forecast_ri_humidity``,
``forecast_ri_wind``). Instead of registering duplicate contracts, this
scaffold generates persistence-based forecast records that conform to those
schemas so downstream publishers can write to the same Unity Catalog tables.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseForecastConfig,
)

logger = logging.getLogger(__name__)


class DynamicReleaseForecastScaffold:
    """Persistence-based forecast scaffold."""

    def __init__(self, config: DynamicReleaseForecastConfig) -> None:
        self.config = config

    def _generate(
        self, obs_df: pd.DataFrame, value_cols: dict[str, str],
    ) -> pd.DataFrame:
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
        logger.info("Generated %d dynamic-release forecast records", len(records))
        return pd.DataFrame(records)

    def generate_temperature_forecast(self, temp_df: pd.DataFrame) -> pd.DataFrame:
        """Temperature forecast scaffold (min/max/mean)."""
        return self._generate(temp_df, {
            "temperature_min_c": "forecast_temperature_min_c",
            "temperature_max_c": "forecast_temperature_max_c",
            "temperature_mean_c": "forecast_temperature_mean_c",
        })

    def generate_radiation_forecast(self, rad_df: pd.DataFrame) -> pd.DataFrame:
        return self._generate(rad_df,
                              {"radiation_wm2": "forecast_radiation_wm2"})

    def generate_humidity_forecast(self, hum_df: pd.DataFrame) -> pd.DataFrame:
        return self._generate(hum_df, {
            "relative_humidity_mean_pct": "forecast_relative_humidity_pct",
        })

    def generate_wind_forecast(self, wind_df: pd.DataFrame) -> pd.DataFrame:
        return self._generate(wind_df, {
            "wind_speed_mps": "forecast_wind_speed_mps",
            "wind_direction_deg": "forecast_wind_direction_deg",
        })
