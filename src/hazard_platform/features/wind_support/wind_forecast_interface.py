"""Forecast forcing interface scaffold for wind hazard model.

Creates ingestion-ready forecast tables with proper schema structure
for wind speed, direction, and gust forecasts.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.features.wind_support.config import WindForecastConfig

logger = logging.getLogger(__name__)


class WindForecastScaffold:
    """Generates placeholder forecast records for wind forcing.

    Creates forecast rows using persistence (copying observed values forward)
    at configured horizons.

    Args:
        config: Forecast configuration.
    """

    def __init__(self, config: WindForecastConfig) -> None:
        self.config = config

    def generate_forecast(
        self,
        obs_df: pd.DataFrame,
        value_cols: dict[str, str],
        sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder wind forecast from observations.

        Args:
            obs_df: Observation DataFrame with spatial columns, date, and
                value columns to persist forward.
            value_cols: Mapping of source column name to output forecast
                column name (e.g. ``{"wind_speed_mps": "forecast_speed_mps"}``).
            sample_fraction: Fraction of observation records to use as
                forecast issue points.

        Returns:
            Forecast DataFrame with one row per (sample, horizon) pair.
        """
        sample = obs_df.sample(
            frac=min(sample_fraction, 1.0), random_state=42,
        )
        spatial_cols = [
            c for c in obs_df.columns
            if c.startswith("h3_") or c.startswith("centroid_") or c == "grid_cell_id"
        ]

        records: list[dict] = []
        for _, row in sample.iterrows():
            date_val = row.get("date")
            if date_val is None:
                continue
            issue_time = pd.Timestamp(date_val)

            for horizon in self.config.horizons_hours:
                valid_time = issue_time + datetime.timedelta(hours=horizon)
                rec: dict = {
                    "forecast_issue_time": issue_time,
                    "forecast_valid_time": valid_time,
                    "forecast_horizon_hours": horizon,
                }
                for src, dst in value_cols.items():
                    rec[dst] = row.get(src)
                for sc in spatial_cols:
                    if sc in row.index:
                        rec[sc] = row[sc]
                records.append(rec)

        logger.info("Generated %d wind forecast records", len(records))
        return pd.DataFrame(records)
