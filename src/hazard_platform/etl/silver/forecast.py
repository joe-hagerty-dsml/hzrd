"""Forecast interface scaffold for wind data.

Produces ingestion-ready forecast tables with proper schema structure.
Uses persistence forecast (copying observations) as placeholder data.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.config.models import ForecastConfig

logger = logging.getLogger(__name__)


class WindForecastScaffold:
    """Generates placeholder wind forecast data with proper schema structure.

    Creates forecast records by applying persistence forecasting (copying
    observed values forward) to produce schema-compliant forecast tables
    ready for real forecast ingestion.

    Args:
        config: Forecast configuration with horizons and issue frequency.
    """

    def __init__(self, config: ForecastConfig) -> None:
        self.config = config

    def generate_placeholder(
        self,
        wind_df: pd.DataFrame,
        sample_fraction: float = 0.01,
    ) -> pd.DataFrame:
        """Generate placeholder forecast records from wind observations.

        For a sample of observations, creates forecast rows at each configured
        horizon using persistence (copying the observed value as the forecast).

        Args:
            wind_df: Wind observation DataFrame with timestamp, wind_speed_mps,
                wind_direction_deg, gust_speed_mps, and H3 spatial keys.
            sample_fraction: Fraction of observation records to use as
                forecast issue points.

        Returns:
            DataFrame with forecast schema columns including forecast_issue_time,
            forecast_valid_time, forecast_horizon_hours.
        """
        logger.info("Generating placeholder forecasts from %d observations", len(wind_df))

        # Sample observations as forecast issue points
        sample = wind_df.sample(
            frac=min(sample_fraction, 1.0),
            random_state=42,
        )

        spatial_cols = [c for c in wind_df.columns if c.startswith("h3_") or c.startswith("centroid_")]

        records = []
        for _, row in sample.iterrows():
            issue_time = row.get("timestamp")
            if issue_time is None:
                continue

            if isinstance(issue_time, str):
                issue_time = pd.to_datetime(issue_time)

            for horizon in self.config.horizons_hours:
                valid_time = issue_time + datetime.timedelta(hours=horizon)

                rec = {
                    "forecast_issue_time": issue_time,
                    "forecast_valid_time": valid_time,
                    "forecast_horizon_hours": horizon,
                    "forecast_speed_mps": row.get("wind_speed_mps"),
                    "forecast_direction_deg": row.get("wind_direction_deg"),
                    "forecast_gust_mps": row.get("gust_speed_mps"),
                }

                # Copy spatial keys
                for sc in spatial_cols:
                    if sc in row.index:
                        rec[sc] = row[sc]

                records.append(rec)

        logger.info("Generated %d placeholder forecast records", len(records))
        return pd.DataFrame(records)
