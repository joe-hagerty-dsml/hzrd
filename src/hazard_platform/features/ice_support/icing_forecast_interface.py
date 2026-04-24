"""Forecast forcing interface scaffold for ice accretion model."""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.features.ice_support.config import IcingForecastConfig

logger = logging.getLogger(__name__)


class IcingForecastScaffold:
    """Generates placeholder forecast records for icing forcing."""

    def __init__(self, config: IcingForecastConfig) -> None:
        self.config = config

    def generate_forecast(
        self, obs_df: pd.DataFrame, value_cols: dict[str, str],
        sample_fraction: float = 0.02,
    ) -> pd.DataFrame:
        sample = obs_df.sample(frac=min(sample_fraction, 1.0), random_state=42)
        spatial_cols = [c for c in obs_df.columns
                        if c.startswith("h3_") or c.startswith("centroid_") or c == "grid_cell_id"]
        records = []
        for _, row in sample.iterrows():
            date_val = row.get("date")
            if date_val is None:
                continue
            issue_time = pd.Timestamp(date_val)
            for horizon in self.config.horizons_hours:
                rec = {"forecast_issue_time": issue_time,
                       "forecast_valid_time": issue_time + datetime.timedelta(hours=horizon),
                       "forecast_horizon_hours": horizon}
                for src, dst in value_cols.items():
                    rec[dst] = row.get(src)
                for sc in spatial_cols:
                    if sc in row.index:
                        rec[sc] = row[sc]
                records.append(rec)
        logger.info("Generated %d icing forecast records", len(records))
        return pd.DataFrame(records)
