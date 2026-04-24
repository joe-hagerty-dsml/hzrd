"""Cumulative wind exposure computation.

Computes rolling-window wind exposure metrics including cumulative
speed-hours and dynamic pressure for each H3 cell over time.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import CumulativeExposureConfig

logger = logging.getLogger(__name__)


class CumulativeExposureBuilder:
    """Builds cumulative wind exposure metrics over rolling windows.

    Computes:
    - cumulative_speed_mps_hours: sum(speed * dt) over window
    - max_speed_in_window_mps: max wind speed in window
    - dynamic_pressure_pa: 0.5 * rho * v_max^2

    Args:
        config: Cumulative exposure configuration.
    """

    def __init__(self, config: CumulativeExposureConfig) -> None:
        self.config = config

    def build(
        self,
        wind_df: pd.DataFrame,
        h3_col: str = "h3_index_res9",
        speed_col: str = "wind_speed_mps",
        timestamp_col: str = "timestamp",
    ) -> pd.DataFrame:
        """Build cumulative exposure metrics from wind observations.

        Args:
            wind_df: DataFrame with wind speed and timestamp columns.
            h3_col: H3 index column name.
            speed_col: Wind speed column name.
            timestamp_col: Timestamp column name.

        Returns:
            DataFrame with cumulative exposure metrics per cell and timestamp.
        """
        logger.info("Computing cumulative exposure (window=%dh)", self.config.rolling_window_hours)

        df = wind_df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.sort_values([h3_col, timestamp_col])

        window_td = pd.Timedelta(hours=self.config.rolling_window_hours)
        rho = self.config.dynamic_pressure_rho_kg_m3

        records = []
        for cell, group in df.groupby(h3_col):
            group = group.sort_values(timestamp_col).reset_index(drop=True)
            speeds = group[speed_col].values
            times = group[timestamp_col].values

            for i in range(len(group)):
                current_time = times[i]
                window_start = current_time - window_td

                # Find records within window
                mask = (times >= window_start) & (times <= current_time)
                window_speeds = speeds[mask]

                if len(window_speeds) == 0:
                    continue

                # Compute actual time deltas for speed-hours integration
                window_times = times[mask]
                if len(window_times) > 1:
                    dt_hours = np.diff(window_times.astype("datetime64[s]").astype(np.float64)) / 3600.0
                    # Trapezoidal-style: use each dt with the speed at the end of the interval
                    cumulative = float(np.sum(window_speeds[1:] * dt_hours))
                else:
                    cumulative = 0.0
                max_speed = float(np.max(window_speeds))
                dyn_pressure = 0.5 * rho * max_speed ** 2

                spatial_row = group.iloc[i]
                rec = {
                    h3_col: cell,
                    "timestamp": pd.Timestamp(current_time),
                    "rolling_window_hours": self.config.rolling_window_hours,
                    "cumulative_speed_mps_hours": round(cumulative, 2),
                    "max_speed_in_window_mps": round(max_speed, 2),
                    "dynamic_pressure_pa": round(dyn_pressure, 2),
                }

                # Copy spatial keys
                for col_name in spatial_row.index:
                    if (col_name.startswith("h3_") or col_name.startswith("centroid_")) and col_name not in rec:
                        rec[col_name] = spatial_row[col_name]

                records.append(rec)

        logger.info("Computed %d cumulative exposure records", len(records))
        return pd.DataFrame(records)
