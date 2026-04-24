"""Mock data generators for soil saturation precursor datasets.

Generates physically plausible synthetic meteorological, soil property,
and terrain data for Rhode Island development.
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.soil_support.config import SoilMockConfig, SoilSupportConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)

_HSG_LABELS = ["A", "B", "C", "D"]
_DRAINAGE_LABELS = [
    "excessively_drained", "well_drained", "moderately_well",
    "somewhat_poorly", "poorly", "very_poorly",
]
_WETNESS_LABELS = ["dry", "moist", "wet", "saturated"]


def generate_mock_precipitation(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: SoilMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily precipitation with seasonal and spatial correlation.

    Args:
        grid: Domain grid with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration.
        mock_cfg: Soil mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        DataFrame with date, h3_index_res9, precipitation_mm columns.
    """
    seed = mock_cfg.seed + 1000
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    records = []
    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        seasonal = 0.5 * (1 + np.cos(2 * np.pi * (doy - 100) / 365))
        rain_prob = 0.25 + 0.15 * seasonal

        day_seed = seed + day_idx * 13
        field = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.12)

        rain_mask = field > (1.0 - rain_prob)
        amounts = np.zeros(n_cells)
        if np.any(rain_mask):
            intensity_field = generate_correlated_field(
                lats[rain_mask], lons[rain_mask], seed=day_seed + 1, correlation_length_deg=0.08,
            )
            amounts[rain_mask] = scale_field(
                intensity_field, mock_cfg.precip_daily_range_mm[0], mock_cfg.precip_daily_range_mm[1] * seasonal,
            )

        for i in range(n_cells):
            records.append({
                "h3_index_res9": h3_indices[i],
                "date": date,
                "precipitation_mm": round(float(amounts[i]), 2),
            })

    return pd.DataFrame(records)


def generate_mock_temperature(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: SoilMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily temperature with seasonal cycle.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Soil mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        DataFrame with date, h3_index_res9, temperature_min/max/mean_c.
    """
    seed = mock_cfg.seed + 2000
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    records = []
    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        # Seasonal: cold in winter, warm in summer
        seasonal_mean = mock_cfg.temp_mean_annual_c + 13 * np.cos(2 * np.pi * (doy - 200) / 365)

        day_seed = seed + day_idx * 7
        spatial = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.15)

        for i in range(n_cells):
            mean_t = seasonal_mean + (spatial[i] - 0.5) * 4
            diurnal = 4 + rng.uniform(0, 4)
            records.append({
                "h3_index_res9": h3_indices[i],
                "date": date,
                "temperature_min_c": round(float(mean_t - diurnal / 2), 1),
                "temperature_max_c": round(float(mean_t + diurnal / 2), 1),
                "temperature_mean_c": round(float(mean_t), 1),
            })

    return pd.DataFrame(records)


def generate_mock_met_scalars(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: SoilMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock VPD, radiation, and humidity time series.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Soil mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        Dict with keys 'vpd', 'radiation', 'humidity', each a DataFrame.
    """
    seed = mock_cfg.seed + 3000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    vpd_records, rad_records, hum_records = [], [], []

    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        summer_factor = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))
        day_seed = seed + day_idx * 11

        vpd_field = generate_correlated_field(lats, lons, seed=day_seed, correlation_length_deg=0.1)
        rad_field = generate_correlated_field(lats, lons, seed=day_seed + 1, correlation_length_deg=0.12)
        hum_field = generate_correlated_field(lats, lons, seed=day_seed + 2, correlation_length_deg=0.1)

        for i in range(n_cells):
            vpd_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "vpd_kpa": round(float(scale_field(
                    np.array([vpd_field[i]]),
                    mock_cfg.vpd_range_kpa[0], mock_cfg.vpd_range_kpa[1] * summer_factor + 0.5,
                )[0]), 3),
            })
            rad_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "radiation_wm2": round(float(scale_field(
                    np.array([rad_field[i]]),
                    mock_cfg.radiation_range_wm2[0],
                    mock_cfg.radiation_range_wm2[0] + (mock_cfg.radiation_range_wm2[1] - mock_cfg.radiation_range_wm2[0]) * summer_factor,
                )[0]), 1),
            })
            hum_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "relative_humidity_pct": round(float(scale_field(
                    np.array([hum_field[i]]),
                    mock_cfg.humidity_range_pct[0],
                    mock_cfg.humidity_range_pct[1] - 20 * summer_factor,
                )[0]), 1),
            })

    return {
        "vpd": pd.DataFrame(vpd_records),
        "radiation": pd.DataFrame(rad_records),
        "humidity": pd.DataFrame(hum_records),
    }


def generate_mock_soil_properties(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: SoilMockConfig,
) -> dict[str, pd.DataFrame]:
    """Generate mock SSURGO-like soil property layers.

    Produces hydrologic group, drainage class, permeability, AWC, texture,
    restrictive depth, and wetness tables — all spatially correlated.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Soil mock parameters.

    Returns:
        Dict with keys for each soil property table.
    """
    seed = mock_cfg.seed + 4000
    rng = np.random.default_rng(seed)
    n = len(grid)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    h3_indices = grid["h3_index_res9"].values

    # Hydrologic group
    hsg_field = generate_correlated_field(lats, lons, seed=seed, correlation_length_deg=0.06)
    hsg_idx = np.clip((hsg_field * 4).astype(int), 0, 3)
    hsg = [_HSG_LABELS[i] for i in hsg_idx]
    hsg_numeric = hsg_idx.astype(float) + 1.0

    # Drainage class
    drain_field = generate_correlated_field(lats, lons, seed=seed + 1, correlation_length_deg=0.07)
    drain_idx = np.clip((drain_field * len(_DRAINAGE_LABELS)).astype(int), 0, len(_DRAINAGE_LABELS) - 1)
    drainage = [_DRAINAGE_LABELS[i] for i in drain_idx]

    # Permeability
    perm_field = generate_correlated_field(lats, lons, seed=seed + 2, correlation_length_deg=0.05)
    permeability = scale_field(perm_field, mock_cfg.permeability_range_um_s[0], mock_cfg.permeability_range_um_s[1])

    # AWC
    awc_field = generate_correlated_field(lats, lons, seed=seed + 3, correlation_length_deg=0.06)
    awc = scale_field(awc_field, mock_cfg.awc_range_cm_cm[0], mock_cfg.awc_range_cm_cm[1])

    # Texture (reuse existing mock soils pattern)
    textures_available = ["sandy_loam", "loam", "silt_loam", "clay_loam", "sand", "clay"]
    tex_field = generate_correlated_field(lats, lons, seed=seed + 4, correlation_length_deg=0.06)
    tex_idx = np.clip((tex_field * len(textures_available)).astype(int), 0, len(textures_available) - 1)
    texture = [textures_available[i] for i in tex_idx]

    # Particle fractions from texture
    tex_fracs = {
        "sand": (5, 90, 5), "sandy_loam": (12, 60, 28), "loam": (20, 40, 40),
        "silt_loam": (15, 20, 65), "clay_loam": (32, 30, 38), "clay": (50, 25, 25),
    }
    clay_pct = np.array([tex_fracs.get(t, (20, 40, 40))[0] + rng.uniform(-3, 3) for t in texture])
    sand_pct = np.array([tex_fracs.get(t, (20, 40, 40))[1] + rng.uniform(-3, 3) for t in texture])
    silt_pct = 100.0 - clay_pct - sand_pct
    total = clay_pct + sand_pct + silt_pct
    clay_pct = clay_pct / total * 100
    sand_pct = sand_pct / total * 100
    silt_pct = silt_pct / total * 100

    # Restrictive depth
    rdepth_field = generate_correlated_field(lats, lons, seed=seed + 5, correlation_length_deg=0.05)
    restrictive_depth = scale_field(
        rdepth_field, mock_cfg.restrictive_depth_range_cm[0], mock_cfg.restrictive_depth_range_cm[1],
    )

    # Wetness
    wet_field = generate_correlated_field(lats, lons, seed=seed + 6, correlation_length_deg=0.07)
    depth_to_wt = scale_field(wet_field, 10, 200)
    wet_idx = np.clip((wet_field * len(_WETNESS_LABELS)).astype(int), 0, len(_WETNESS_LABELS) - 1)
    wetness = [_WETNESS_LABELS[i] for i in wet_idx]

    base = {"h3_index_res9": h3_indices}

    return {
        "hydrologic_group": pd.DataFrame({**base, "hydrologic_group": hsg, "hydrologic_group_numeric": hsg_numeric}),
        "drainage_class": pd.DataFrame({**base, "drainage_class": drainage}),
        "permeability": pd.DataFrame({**base, "permeability_um_s": np.round(permeability, 3)}),
        "awc": pd.DataFrame({**base, "awc_cm_cm": np.round(awc, 4)}),
        "texture": pd.DataFrame({**base, "texture_class": texture, "clay_pct": np.round(clay_pct, 1), "sand_pct": np.round(sand_pct, 1), "silt_pct": np.round(silt_pct, 1)}),
        "restrictive_depth": pd.DataFrame({**base, "restrictive_depth_cm": np.round(restrictive_depth, 1)}),
        "wetness": pd.DataFrame({**base, "depth_to_water_table_cm": np.round(depth_to_wt, 1), "wetness_class": wetness}),
    }


def generate_mock_terrain_hydrology(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: SoilMockConfig,
) -> dict[str, pd.DataFrame]:
    """Generate mock flow accumulation, TWI, and relief position.

    Uses existing terrain elevation/slope from the domain grid to derive
    physically plausible hydrologic terrain variables.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Soil mock parameters.

    Returns:
        Dict with keys 'flow_accumulation', 'twi', 'relief_position'.
    """
    seed = mock_cfg.seed + 5000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    h3_indices = grid["h3_index_res9"].values

    # Flow accumulation: higher in valleys (lower elevation, correlated)
    fa_field = generate_correlated_field(lats, lons, seed=seed, correlation_length_deg=0.08)
    # Log-normal distribution for flow accumulation
    fa_raw = np.exp(fa_field * 6 + 1)  # range roughly 2.7 to ~400
    fa_log = np.log(fa_raw + 1)

    # TWI: ln(FA / tan(slope)), use mocked slope
    slope_field = generate_correlated_field(lats, lons, seed=seed + 1, correlation_length_deg=0.05)
    slope_rad = slope_field * 0.3 + 0.01  # 0.01 to 0.31 radians
    twi = np.log(fa_raw / np.tan(np.clip(slope_rad, 0.01, np.pi / 4)))
    twi = np.clip(twi, 0, 25)

    # Relief position: 0=valley, 1=ridge
    relief_field = generate_correlated_field(lats, lons, seed=seed + 2, correlation_length_deg=0.06)

    return {
        "flow_accumulation": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "flow_accumulation_cells": np.round(fa_raw, 1),
            "flow_accumulation_log": np.round(fa_log, 3),
        }),
        "twi": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "twi": np.round(twi, 3),
        }),
        "relief_position": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "relief_position": np.round(relief_field, 4),
        }),
    }
