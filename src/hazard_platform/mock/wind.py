"""Mock wind observation data generator (speed, direction, gusts)."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig, WindMockConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range


def generate_mock_wind(
    grid: pd.DataFrame,
    config: DomainConfig,
    wind_mock_config: WindMockConfig | None = None,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
    station_fraction: float = 0.15,
) -> pd.DataFrame:
    """Generate mock wind observation time series data.

    Produces hourly wind observations from a subset of grid cells
    (simulating weather station coverage). Includes seasonal modulation
    and spatial correlation.

    Args:
        grid: Domain grid DataFrame with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration.
        wind_mock_config: Wind mock parameters. Falls back to config.mock.wind.
        start_date: Start of time series.
        end_date: End of time series.
        station_fraction: Fraction of grid cells to use as stations.

    Returns:
        DataFrame with columns: latitude, longitude, timestamp,
        wind_speed_mps, wind_direction_deg, gust_speed_mps,
        measurement_height_m, station_id.
    """
    wmc = wind_mock_config or config.mock.wind
    if wmc is None:
        raise ValueError("No wind mock config provided in domain config or as argument")

    seed = config.mock.seed + 500
    rng = np.random.default_rng(seed)

    # Sample station locations from grid
    n_cells = len(grid)
    n_stations = max(1, int(n_cells * station_fraction))
    station_indices = rng.choice(n_cells, size=n_stations, replace=False)
    station_grid = grid.iloc[station_indices].reset_index(drop=True)

    lats = station_grid["centroid_lat"].values
    lons = station_grid["centroid_lon"].values
    station_ids = [f"WS{i:04d}" for i in range(n_stations)]

    dates = generate_daily_range(start_date, end_date)
    hours_per_day = wmc.hourly_records_per_day
    speed_min, speed_max = wmc.speed_range_mps

    records = []

    for day_idx, date in enumerate(dates):
        day_of_year = date.timetuple().tm_yday
        # Seasonal: peak in winter, trough in summer
        seasonal = 0.5 * (1 + np.cos(2 * np.pi * (day_of_year - 15) / 365))

        for hour in range(0, 24, max(1, 24 // hours_per_day)):
            ts = datetime.datetime(date.year, date.month, date.day, hour)
            day_seed = seed + day_idx * 31 + hour

            # Spatially correlated wind speed
            speed_field = generate_correlated_field(
                lats, lons, seed=day_seed, correlation_length_deg=0.1
            )
            mean_speed = 3.0 + 8.0 * (wmc.seasonal_amplitude * seasonal + (1 - wmc.seasonal_amplitude) * 0.5)
            speeds = scale_field(
                speed_field,
                low=speed_min,
                high=min(speed_max, mean_speed * 3),
            )
            speeds = np.clip(speeds, speed_min, speed_max)

            # Direction centered on dominant with spread
            dir_field = generate_correlated_field(
                lats, lons, seed=day_seed + 1, correlation_length_deg=0.15
            )
            directions = (
                wmc.dominant_direction_deg
                + (dir_field - 0.5) * wmc.direction_spread_deg * 2
            ) % 360

            # Gust speed >= wind speed
            gust_field = generate_correlated_field(
                lats, lons, seed=day_seed + 2, correlation_length_deg=0.08
            )
            gust_multiplier = 1.3 + 0.4 * gust_field
            gusts = speeds * gust_multiplier

            for i in range(n_stations):
                records.append({
                    "latitude": lats[i],
                    "longitude": lons[i],
                    "timestamp": ts,
                    "wind_speed_mps": round(float(speeds[i]), 2),
                    "wind_direction_deg": round(float(directions[i]), 1),
                    "gust_speed_mps": round(float(gusts[i]), 2),
                    "measurement_height_m": 10.0,
                    "station_id": station_ids[i],
                })

    return pd.DataFrame(records)
