"""Mock data generators for ice accretion precursor datasets."""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.ice_support.config import IcingMockConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)


def generate_mock_temperature(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: IcingMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock daily min/max/mean temperature for icing support."""
    seed = mock_cfg.seed + 1000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    min_r, max_r, mean_r = [], [], []

    for di, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        seasonal = mock_cfg.temp_mean_annual_c + mock_cfg.temp_seasonal_amplitude_c * np.cos(2 * np.pi * (doy - 200) / 365)
        sp = generate_correlated_field(lats, lons, seed=seed + di * 7, correlation_length_deg=0.15)
        dr = generate_correlated_field(lats, lons, seed=seed + di * 7 + 1, correlation_length_deg=0.1)
        for i in range(n_cells):
            t_m = seasonal + (sp[i] - 0.5) * 4
            diurnal = scale_field(np.array([dr[i]]), 3.0, 15.0)[0]
            t_lo = max(mock_cfg.temp_min_range_c[0], t_m - diurnal / 2)
            t_hi = min(mock_cfg.temp_max_range_c[1], t_m + diurnal / 2)
            t_avg = (t_lo + t_hi) / 2
            min_r.append({"h3_index_res9": h3[i], "date": date, "temperature_min_c": round(float(t_lo), 1)})
            max_r.append({"h3_index_res9": h3[i], "date": date, "temperature_max_c": round(float(t_hi), 1)})
            mean_r.append({"h3_index_res9": h3[i], "date": date, "temperature_mean_c": round(float(t_avg), 1)})

    return {"min": pd.DataFrame(min_r), "max": pd.DataFrame(max_r), "mean": pd.DataFrame(mean_r)}


def generate_mock_precipitation(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: IcingMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily precipitation."""
    seed = mock_cfg.seed + 2000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    records = []

    for di, date in enumerate(dates):
        field = generate_correlated_field(lats, lons, seed=seed + di * 13, correlation_length_deg=0.12)
        rain_prob = 0.30
        rain_mask = field > (1.0 - rain_prob)
        intensity = generate_correlated_field(lats, lons, seed=seed + di * 13 + 1, correlation_length_deg=0.08)
        for i in range(n_cells):
            p = 0.0
            if rain_mask[i]:
                p = scale_field(np.array([intensity[i]]), 0.0, mock_cfg.precip_daily_range_mm[1])[0]
            records.append({"h3_index_res9": h3[i], "date": date, "precipitation_mm": round(float(p), 2)})

    return pd.DataFrame(records)


def generate_mock_humidity(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: IcingMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock humidity variables (support, min, max, specific)."""
    seed = mock_cfg.seed + 3000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    sup_r, min_r, max_r, spec_r = [], [], [], []

    for di, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        winter_factor = 0.5 * (1 + np.cos(2 * np.pi * (doy - 15) / 365))
        hf = generate_correlated_field(lats, lons, seed=seed + di * 11, correlation_length_deg=0.1)
        df = generate_correlated_field(lats, lons, seed=seed + di * 11 + 1, correlation_length_deg=0.08)
        for i in range(n_cells):
            mean_h = scale_field(np.array([hf[i]]), mock_cfg.humidity_range_pct[0], mock_cfg.humidity_range_pct[1])[0]
            diurnal = scale_field(np.array([df[i]]), 5.0, 25.0)[0]
            min_h = max(mock_cfg.min_humidity_range_pct[0], mean_h - diurnal / 2)
            max_h = min(mock_cfg.max_humidity_range_pct[1], mean_h + diurnal / 2)
            spec_h = np.clip(mean_h / 100 * 8 + winter_factor * 2, *mock_cfg.specific_humidity_range_g_kg)
            sup_r.append({"h3_index_res9": h3[i], "date": date,
                          "relative_humidity_mean_pct": round(float(mean_h), 1),
                          "relative_humidity_min_pct": round(float(min_h), 1),
                          "relative_humidity_max_pct": round(float(max_h), 1)})
            min_r.append({"h3_index_res9": h3[i], "date": date, "relative_humidity_min_pct": round(float(min_h), 1)})
            max_r.append({"h3_index_res9": h3[i], "date": date, "relative_humidity_max_pct": round(float(max_h), 1)})
            spec_r.append({"h3_index_res9": h3[i], "date": date, "specific_humidity_g_kg": round(float(spec_h), 2)})

    return {"support": pd.DataFrame(sup_r), "min": pd.DataFrame(min_r),
            "max": pd.DataFrame(max_r), "specific": pd.DataFrame(spec_r)}


def generate_mock_wind(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: IcingMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock wind speed, direction, and gust factor."""
    seed = mock_cfg.seed + 5000
    rng = np.random.default_rng(seed)
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    spd_r, dir_r, gust_r = [], [], []

    for di, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        winter_boost = 0.5 * (1 + np.cos(2 * np.pi * (doy - 15) / 365))
        sf = generate_correlated_field(lats, lons, seed=seed + di * 7, correlation_length_deg=0.12)
        for i in range(n_cells):
            spd = scale_field(np.array([sf[i]]), mock_cfg.wind_speed_range_mps[0],
                              mock_cfg.wind_speed_range_mps[1] * (0.5 + 0.5 * winter_boost))[0]
            direction = rng.uniform(*mock_cfg.wind_direction_range_deg)
            gust = rng.uniform(*mock_cfg.gust_factor_range)
            spd_r.append({"h3_index_res9": h3[i], "date": date, "wind_speed_mps": round(float(spd), 2)})
            dir_r.append({"h3_index_res9": h3[i], "date": date, "wind_direction_deg": round(float(direction), 1)})
            gust_r.append({"h3_index_res9": h3[i], "date": date, "gust_factor": round(float(gust), 3)})

    return {"speed": pd.DataFrame(spd_r), "direction": pd.DataFrame(dir_r), "gust": pd.DataFrame(gust_r)}
