"""Mock data generators for thermal stress precursor datasets."""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.thermal_support.config import ThermalMockConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)


def generate_mock_temperature(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: ThermalMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock daily min/max/mean temperature.

    Seasonal cycle with spatial correlation and realistic diurnal range.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Thermal mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        Dict with keys 'min', 'max', 'mean', each a DataFrame.
    """
    seed = mock_cfg.seed + 1000
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    min_records, max_records, mean_records = [], [], []

    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        seasonal_mean = mock_cfg.temp_mean_annual_c + mock_cfg.temp_seasonal_amplitude_c * np.cos(
            2 * np.pi * (doy - 200) / 365
        )

        day_seed = seed + day_idx * 7
        spatial = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.15)
        diurnal_field = generate_correlated_field(lats, lons, seed=day_seed + 1, correlation_length_deg=0.1)

        for i in range(n_cells):
            t_mean = seasonal_mean + (spatial[i] - 0.5) * 4
            diurnal = scale_field(
                np.array([diurnal_field[i]]),
                mock_cfg.min_diurnal_range_c,
                mock_cfg.max_diurnal_range_c,
            )[0]
            t_min = max(mock_cfg.temp_min_range_c[0], t_mean - diurnal / 2)
            t_max = min(mock_cfg.temp_max_range_c[1], t_mean + diurnal / 2)
            t_mean_actual = (t_min + t_max) / 2.0

            min_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "temperature_min_c": round(float(t_min), 1),
            })
            max_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "temperature_max_c": round(float(t_max), 1),
            })
            mean_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "temperature_mean_c": round(float(t_mean_actual), 1),
            })

    return {
        "min": pd.DataFrame(min_records),
        "max": pd.DataFrame(max_records),
        "mean": pd.DataFrame(mean_records),
    }


def generate_mock_radiation(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: ThermalMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily surface radiation."""
    seed = mock_cfg.seed + 2000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    records = []
    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        summer_factor = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
        day_seed = seed + day_idx * 11
        field = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.12)

        for i in range(n_cells):
            rad = scale_field(
                np.array([field[i]]),
                mock_cfg.radiation_range_wm2[0],
                mock_cfg.radiation_range_wm2[0]
                + (mock_cfg.radiation_range_wm2[1] - mock_cfg.radiation_range_wm2[0]) * summer_factor,
            )[0]
            records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "radiation_wm2": round(float(rad), 1),
            })
    return pd.DataFrame(records)


def generate_mock_humidity(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: ThermalMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock humidity variables (support, min, max)."""
    seed = mock_cfg.seed + 3000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    support_records, min_records, max_records = [], [], []

    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        summer_factor = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
        day_seed = seed + day_idx * 11
        hum_field = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.1)
        diurnal_field = generate_correlated_field(lats, lons, seed=day_seed + 1, correlation_length_deg=0.08)

        for i in range(n_cells):
            mean_hum = scale_field(
                np.array([hum_field[i]]),
                mock_cfg.humidity_range_pct[0],
                mock_cfg.humidity_range_pct[1] - 15 * (1 - summer_factor),
            )[0]
            diurnal = scale_field(np.array([diurnal_field[i]]), 5.0, 25.0)[0]
            min_hum = max(mock_cfg.min_humidity_range_pct[0], mean_hum - diurnal / 2)
            max_hum = min(mock_cfg.max_humidity_range_pct[1], mean_hum + diurnal / 2)

            support_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "relative_humidity_mean_pct": round(float(mean_hum), 1),
                "relative_humidity_min_pct": round(float(min_hum), 1),
                "relative_humidity_max_pct": round(float(max_hum), 1),
            })
            min_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "relative_humidity_min_pct": round(float(min_hum), 1),
            })
            max_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "relative_humidity_max_pct": round(float(max_hum), 1),
            })

    return {
        "support": pd.DataFrame(support_records),
        "min": pd.DataFrame(min_records),
        "max": pd.DataFrame(max_records),
    }


def generate_mock_vpd(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: ThermalMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock vapor pressure deficit."""
    seed = mock_cfg.seed + 4000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    records = []
    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        summer_factor = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
        day_seed = seed + day_idx * 13
        field = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.1)

        for i in range(n_cells):
            vpd = scale_field(
                np.array([field[i]]),
                mock_cfg.vpd_range_kpa[0],
                mock_cfg.vpd_range_kpa[0]
                + (mock_cfg.vpd_range_kpa[1] - mock_cfg.vpd_range_kpa[0]) * summer_factor,
            )[0]
            records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "vpd_kpa": round(float(vpd), 3),
            })
    return pd.DataFrame(records)
