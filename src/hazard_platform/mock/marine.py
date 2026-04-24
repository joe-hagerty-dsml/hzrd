"""Mock marine exposure data generator (wave height, storm surge, SST, wind)."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range


def generate_mock_marine(
    grid: pd.DataFrame,
    config: DomainConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock marine exposure time series data.

    Produces daily marine conditions with seasonal patterns and spatial correlation.
    Wave heights and winds are higher in winter. Storm surge events are sparse.

    Args:
        grid: Domain grid DataFrame with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration with mock marine parameters.
        start_date: Start of time series.
        end_date: End of time series.

    Returns:
        DataFrame with columns: latitude, longitude, date, significant_wave_height_m,
        max_wave_height_m, storm_surge_m, sea_surface_temp_c, wind_speed_10m_mps.
    """
    marine_cfg = config.mock.marine
    seed = config.mock.seed + 400
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)

    records = []

    for day_idx, date in enumerate(dates):
        day_of_year = date.timetuple().tm_yday
        # Seasonal factor: peak in winter (Dec-Feb), trough in summer
        seasonal = 0.5 * (1 + np.cos(2 * np.pi * (day_of_year - 15) / 365))

        day_seed = seed + day_idx * 7
        wave_field = generate_correlated_field(
            lats, lons, seed=day_seed, correlation_length_deg=0.1
        )

        # Significant wave height with seasonal modulation
        wh_min, wh_max = marine_cfg.wave_height_range_m
        sig_wave = scale_field(
            wave_field,
            low=wh_min * (0.3 + 0.7 * seasonal),
            high=wh_max * (0.4 + 0.6 * seasonal),
        )

        # Max wave ~1.5-2x significant
        max_wave = sig_wave * (1.5 + 0.5 * rng.random(n_cells))

        # Storm surge: rare events (~2% of days)
        surge_field = generate_correlated_field(
            lats, lons, seed=day_seed + 1, correlation_length_deg=0.15
        )
        surge_mask = rng.random() < 0.02
        sh_max = marine_cfg.surge_height_range_m[1]
        storm_surge = surge_field * sh_max * (1.0 if surge_mask else 0.05)

        # SST: seasonal (warm in summer, cold in winter)
        sst_base = 8 + 12 * (1 - seasonal)
        sst_variation = generate_correlated_field(
            lats, lons, seed=day_seed + 2, correlation_length_deg=0.12
        )
        sst = sst_base + (sst_variation - 0.5) * 3

        # Wind speed: correlated with waves
        wind_base = 3 + 12 * seasonal
        wind_field = generate_correlated_field(
            lats, lons, seed=day_seed + 3, correlation_length_deg=0.08
        )
        wind_speed = np.clip(wind_base + (wind_field - 0.5) * 8, 0.5, 35)

        for i in range(n_cells):
            records.append({
                "latitude": lats[i],
                "longitude": lons[i],
                "date": date,
                "significant_wave_height_m": round(float(sig_wave[i]), 2),
                "max_wave_height_m": round(float(max_wave[i]), 2),
                "storm_surge_m": round(float(storm_surge[i]), 3),
                "sea_surface_temp_c": round(float(sst[i]), 1),
                "wind_speed_10m_mps": round(float(wind_speed[i]), 1),
            })

    return pd.DataFrame(records)
