"""Mock data generators for wet snow accretion precursor datasets.

Reuses patterns from ice_mock_generator but with snow-specific seed offsets.
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.snow_support.config import SnowMockConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)


def generate_mock_temperature(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SnowMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    seed = mock_cfg.seed + 1000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n = len(grid); dates = generate_daily_range(start_date, end_date); h3 = grid["h3_index_res9"].values
    mi, ma, me = [], [], []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        s = mock_cfg.temp_mean_annual_c + mock_cfg.temp_seasonal_amplitude_c * np.cos(2*np.pi*(doy-200)/365)
        sp = generate_correlated_field(lats, lons, seed=seed+di*7, correlation_length_deg=0.15)
        dr = generate_correlated_field(lats, lons, seed=seed+di*7+1, correlation_length_deg=0.1)
        for i in range(n):
            tm = s + (sp[i]-0.5)*4; diu = scale_field(np.array([dr[i]]), 3.0, 15.0)[0]
            tl = max(mock_cfg.temp_min_range_c[0], tm-diu/2); th = min(mock_cfg.temp_max_range_c[1], tm+diu/2)
            mi.append({"h3_index_res9": h3[i], "date": d, "temperature_min_c": round(float(tl),1)})
            ma.append({"h3_index_res9": h3[i], "date": d, "temperature_max_c": round(float(th),1)})
            me.append({"h3_index_res9": h3[i], "date": d, "temperature_mean_c": round(float((tl+th)/2),1)})
    return {"min": pd.DataFrame(mi), "max": pd.DataFrame(ma), "mean": pd.DataFrame(me)}


def generate_mock_precipitation(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SnowMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    seed = mock_cfg.seed + 2000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n = len(grid); dates = generate_daily_range(start_date, end_date); h3 = grid["h3_index_res9"].values
    recs = []
    for di, d in enumerate(dates):
        f = generate_correlated_field(lats, lons, seed=seed+di*13, correlation_length_deg=0.12)
        intf = generate_correlated_field(lats, lons, seed=seed+di*13+1, correlation_length_deg=0.08)
        mask = f > 0.7
        for i in range(n):
            p = scale_field(np.array([intf[i]]), 0.0, mock_cfg.precip_daily_range_mm[1])[0] if mask[i] else 0.0
            recs.append({"h3_index_res9": h3[i], "date": d, "precipitation_mm": round(float(p),2)})
    return pd.DataFrame(recs)


def generate_mock_humidity(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SnowMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    seed = mock_cfg.seed + 3000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n = len(grid); dates = generate_daily_range(start_date, end_date); h3 = grid["h3_index_res9"].values
    sup, spc = [], []
    for di, d in enumerate(dates):
        hf = generate_correlated_field(lats, lons, seed=seed+di*11, correlation_length_deg=0.1)
        for i in range(n):
            mh = scale_field(np.array([hf[i]]), mock_cfg.humidity_range_pct[0], mock_cfg.humidity_range_pct[1])[0]
            mn = max(mock_cfg.min_humidity_range_pct[0], mh-10); mx = min(mock_cfg.max_humidity_range_pct[1], mh+10)
            sh = np.clip(mh/100*8, *mock_cfg.specific_humidity_range_g_kg)
            sup.append({"h3_index_res9": h3[i], "date": d, "relative_humidity_mean_pct": round(float(mh),1), "relative_humidity_min_pct": round(float(mn),1), "relative_humidity_max_pct": round(float(mx),1)})
            spc.append({"h3_index_res9": h3[i], "date": d, "specific_humidity_g_kg": round(float(sh),2)})
    return {"support": pd.DataFrame(sup), "specific": pd.DataFrame(spc)}


def generate_mock_wind(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SnowMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    seed = mock_cfg.seed + 5000; rng = np.random.default_rng(seed)
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n = len(grid); dates = generate_daily_range(start_date, end_date); h3 = grid["h3_index_res9"].values
    spd, dr = [], []
    for di, d in enumerate(dates):
        sf = generate_correlated_field(lats, lons, seed=seed+di*7, correlation_length_deg=0.12)
        for i in range(n):
            s = scale_field(np.array([sf[i]]), mock_cfg.wind_speed_range_mps[0], mock_cfg.wind_speed_range_mps[1])[0]
            spd.append({"h3_index_res9": h3[i], "date": d, "wind_speed_mps": round(float(s),2)})
            dr.append({"h3_index_res9": h3[i], "date": d, "wind_direction_deg": round(float(rng.uniform(0,360)),1)})
    return {"speed": pd.DataFrame(spd), "direction": pd.DataFrame(dr)}


def generate_mock_radiation(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SnowMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    seed = mock_cfg.seed + 6000
    lats, lons = grid["centroid_lat"].values, grid["centroid_lon"].values
    n = len(grid); dates = generate_daily_range(start_date, end_date); h3 = grid["h3_index_res9"].values
    recs = []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday; sf = 0.5*(1-np.cos(2*np.pi*(doy-172)/365))
        f = generate_correlated_field(lats, lons, seed=seed+di*11, correlation_length_deg=0.12)
        for i in range(n):
            r = scale_field(np.array([f[i]]), mock_cfg.radiation_range_wm2[0], mock_cfg.radiation_range_wm2[0]+(mock_cfg.radiation_range_wm2[1]-mock_cfg.radiation_range_wm2[0])*sf)[0]
            recs.append({"h3_index_res9": h3[i], "date": d, "radiation_wm2": round(float(r),1)})
    return pd.DataFrame(recs)
