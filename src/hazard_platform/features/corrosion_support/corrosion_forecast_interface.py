"""Forecast forcing interface scaffold for atmospheric corrosion model.

Creates ingestion-ready forecast tables with proper schema structure
for precipitation, temperature, humidity, and radiation.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.features.corrosion_support.config import CorrosionForecastConfig

logger = logging.getLogger(__name__)


class CorrosionForecastScaffold:
    """Generates placeholder forecast records for corrosion forcing.

    Creates forecast rows using persistence (copying observed values forward)
    at configured horizons.

    Args:
        config: Forecast configuration.
    """

    def __init__(self, config: CorrosionForecastConfig) -> None:
        self.config = config

    def generate_precipitation_forecast(
        self,
        precip_df: pd.DataFrame,
        sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder precipitation forecast.

        Args:
            precip_df: Observation DataFrame with h3_index_res9, date, precipitation_mm.
            sample_fraction: Fraction of records to use as issue points.

        Returns:
            Forecast DataFrame.
        """
        return self._generate_forecast(
            precip_df, value_col="precipitation_mm",
            output_col="forecast_precipitation_mm",
            sample_fraction=sample_fraction,
        )

    def generate_temperature_forecast(
        self,
        temp_df: pd.DataFrame,
        sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder temperature forecast.

        Args:
            temp_df: Observation DataFrame with temperature_mean_c.
            sample_fraction: Fraction of records.

        Returns:
            Forecast DataFrame.
        """
        return self._generate_forecast(
            temp_df, value_col="temperature_mean_c",
            output_col="forecast_temperature_mean_c",
            sample_fraction=sample_fraction,
        )

    def generate_humidity_forecast(
        self,
        hum_df: pd.DataFrame,
        sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder humidity forecast.

        Args:
            hum_df: Observation DataFrame with relative_humidity_mean_pct.
            sample_fraction: Fraction of records.

        Returns:
            Forecast DataFrame.
        """
        return self._generate_forecast(
            hum_df, value_col="relative_humidity_mean_pct",
            output_col="forecast_humidity_pct",
            sample_fraction=sample_fraction,
        )

    def generate_radiation_forecast(
        self,
        rad_df: pd.DataFrame,
        sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        """Generate placeholder radiation forecast.

        Args:
            rad_df: Observation DataFrame with radiation_wm2.
            sample_fraction: Fraction of records.

        Returns:
            Forecast DataFrame.
        """
        return self._generate_forecast(
            rad_df, value_col="radiation_wm2",
            output_col="forecast_radiation_wm2",
            sample_fraction=sample_fraction,
        )

    def _generate_forecast(
        self,
        obs_df: pd.DataFrame,
        value_col: str,
        output_col: str,
        sample_fraction: float,
    ) -> pd.DataFrame:
        """Generic forecast generator using persistence.

        Args:
            obs_df: Observation DataFrame.
            value_col: Source value column.
            output_col: Output forecast value column.
            sample_fraction: Fraction to sample.

        Returns:
            Forecast DataFrame.
        """
        sample = obs_df.sample(frac=min(sample_fraction, 1.0), random_state=42)
        spatial_cols = [c for c in obs_df.columns if c.startswith("h3_") or c.startswith("centroid_")]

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
                    output_col: row.get(value_col),
                }
                for sc in spatial_cols:
                    if sc in row.index:
                        rec[sc] = row[sc]
                records.append(rec)

        logger.info("Generated %d forecast records for %s", len(records), output_col)
        return pd.DataFrame(records)
