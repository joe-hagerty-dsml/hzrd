"""Mock data generators for atmospheric corrosion precursor datasets.

Generates physically plausible synthetic chemistry, meteorological,
and coastal data for Rhode Island development.
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.corrosion_support.config import CorrosionMockConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)


def generate_mock_chloride_deposition(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: CorrosionMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock chloride dry, wet, total deposition and concentration.

    Chloride deposition is spatially correlated with higher values near the
    coast and seasonal variation (winter storms bring more wet deposition).

    Args:
        grid: Domain grid with h3_index_res9, centroid_lat, centroid_lon.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        Dict with keys 'dry', 'wet', 'total', 'concentration', each a DataFrame.
    """
    seed = mock_cfg.seed + 1000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    # Coastal gradient: cells with higher longitude (closer to coast in RI)
    lon_norm = (lons - lons.min()) / (lons.max() - lons.min() + 1e-10)
    coastal_factor = 1.0 + 2.0 * lon_norm  # 1x to 3x amplification near coast

    dry_records, wet_records, total_records, conc_records = [], [], [], []

    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        # Winter has more wet deposition, summer has more dry
        winter_factor = 0.5 * (1 + np.cos(2 * np.pi * (doy - 15) / 365))
        summer_factor = 1.0 - winter_factor

        day_seed = seed + day_idx * 17

        dry_field = generate_correlated_field(
            lats, lons, seed=day_seed, correlation_length_deg=0.1,
        )
        wet_field = generate_correlated_field(
            lats, lons, seed=day_seed + 1, correlation_length_deg=0.12,
        )
        conc_field = generate_correlated_field(
            lats, lons, seed=day_seed + 2, correlation_length_deg=0.08,
        )

        for i in range(n_cells):
            cf = coastal_factor[i]

            dry_val = scale_field(
                np.array([dry_field[i]]),
                mock_cfg.chloride_dry_range_mg_m2_day[0],
                mock_cfg.chloride_dry_range_mg_m2_day[1] * summer_factor * cf / 3.0,
            )[0]

            wet_val = scale_field(
                np.array([wet_field[i]]),
                mock_cfg.chloride_wet_range_mg_m2_day[0],
                mock_cfg.chloride_wet_range_mg_m2_day[1] * winter_factor * cf / 3.0,
            )[0]

            conc_val = scale_field(
                np.array([conc_field[i]]),
                mock_cfg.chloride_concentration_range_mg_l[0],
                mock_cfg.chloride_concentration_range_mg_l[1] * cf / 3.0,
            )[0]

            total_val = dry_val + wet_val

            dry_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "chloride_dry_mg_m2_day": round(float(dry_val), 3),
            })
            wet_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "chloride_wet_mg_m2_day": round(float(wet_val), 3),
            })
            total_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "chloride_total_mg_m2_day": round(float(total_val), 3),
            })
            conc_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "chloride_concentration_mg_l": round(float(conc_val), 3),
            })

    return {
        "dry": pd.DataFrame(dry_records),
        "wet": pd.DataFrame(wet_records),
        "total": pd.DataFrame(total_records),
        "concentration": pd.DataFrame(conc_records),
    }


def generate_mock_sulfur_deposition(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: CorrosionMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock sulfur dioxide dry and sulfur/nitrogen wet deposition.

    Sulfur deposition has less coastal dependency but correlates with
    prevailing wind direction and urban/industrial proximity.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        Dict with keys 'dry', 'wet', each a DataFrame.
    """
    seed = mock_cfg.seed + 2000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    dry_records, wet_records = [], []

    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        # Heating season increases SO2
        winter_factor = 0.5 * (1 + np.cos(2 * np.pi * (doy - 15) / 365))

        day_seed = seed + day_idx * 13

        dry_field = generate_correlated_field(
            lats, lons, seed=day_seed, correlation_length_deg=0.15,
        )
        wet_field = generate_correlated_field(
            lats, lons, seed=day_seed + 1, correlation_length_deg=0.12,
        )

        for i in range(n_cells):
            dry_val = scale_field(
                np.array([dry_field[i]]),
                mock_cfg.sulfur_dry_range_mg_m2_day[0],
                mock_cfg.sulfur_dry_range_mg_m2_day[1] * (0.5 + 0.5 * winter_factor),
            )[0]

            wet_val = scale_field(
                np.array([wet_field[i]]),
                mock_cfg.sulfur_nitrogen_wet_range_mg_m2_day[0],
                mock_cfg.sulfur_nitrogen_wet_range_mg_m2_day[1] * (0.4 + 0.6 * winter_factor),
            )[0]

            dry_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "sulfur_dry_mg_m2_day": round(float(dry_val), 3),
            })
            wet_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "sulfur_nitrogen_wet_mg_m2_day": round(float(wet_val), 3),
            })

    return {
        "dry": pd.DataFrame(dry_records),
        "wet": pd.DataFrame(wet_records),
    }


def generate_mock_humidity(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: CorrosionMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> dict[str, pd.DataFrame]:
    """Generate mock humidity variables (mean, min, max, specific).

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        Dict with keys 'support', 'min', 'max', 'specific', each a DataFrame.
    """
    seed = mock_cfg.seed + 3000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    support_records, min_records, max_records, specific_records = [], [], [], []

    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        # Summer higher humidity in coastal RI
        summer_factor = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))

        day_seed = seed + day_idx * 11

        hum_field = generate_correlated_field(
            lats, lons, seed=day_seed, correlation_length_deg=0.1,
        )
        diurnal_field = generate_correlated_field(
            lats, lons, seed=day_seed + 1, correlation_length_deg=0.08,
        )

        for i in range(n_cells):
            mean_hum = scale_field(
                np.array([hum_field[i]]),
                mock_cfg.humidity_range_pct[0],
                mock_cfg.humidity_range_pct[1] - 15 * (1 - summer_factor),
            )[0]
            diurnal_range = scale_field(
                np.array([diurnal_field[i]]), 5.0, 25.0,
            )[0]

            min_hum = max(mock_cfg.min_humidity_range_pct[0], mean_hum - diurnal_range / 2)
            max_hum = min(mock_cfg.max_humidity_range_pct[1], mean_hum + diurnal_range / 2)

            # Specific humidity correlated with temperature and RH
            temp_proxy = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            spec_hum = (mean_hum / 100.0) * 3.8 * np.exp(17.67 * temp_proxy / (temp_proxy + 243.5)) * 0.622 / 1013.25 * 1000.0
            spec_hum = np.clip(
                spec_hum,
                mock_cfg.specific_humidity_range_g_kg[0],
                mock_cfg.specific_humidity_range_g_kg[1],
            )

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
            specific_records.append({
                "h3_index_res9": h3_indices[i], "date": date,
                "specific_humidity_g_kg": round(float(spec_hum), 2),
            })

    return {
        "support": pd.DataFrame(support_records),
        "min": pd.DataFrame(min_records),
        "max": pd.DataFrame(max_records),
        "specific": pd.DataFrame(specific_records),
    }


def generate_mock_precipitation(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: CorrosionMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily precipitation for corrosion support.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        DataFrame with h3_index_res9, date, precipitation_mm.
    """
    seed = mock_cfg.seed + 4000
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
                lats, lons, seed=day_seed + 1, correlation_length_deg=0.08,
            )
            amounts[rain_mask] = scale_field(
                intensity_field[rain_mask],
                mock_cfg.precip_daily_range_mm[0],
                mock_cfg.precip_daily_range_mm[1] * seasonal,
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
    mock_cfg: CorrosionMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily temperature for corrosion support.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        DataFrame with h3_index_res9, date, temperature_min/max/mean_c.
    """
    seed = mock_cfg.seed + 5000
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3_indices = grid["h3_index_res9"].values

    records = []
    for day_idx, date in enumerate(dates):
        doy = date.timetuple().tm_yday
        seasonal_mean = mock_cfg.temp_mean_annual_c + 13 * np.cos(
            2 * np.pi * (doy - 200) / 365,
        )

        day_seed = seed + day_idx * 7
        spatial = generate_correlated_field(
            lats, lons, seed=day_seed, correlation_length_deg=0.15,
        )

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


def generate_mock_radiation(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: CorrosionMockConfig,
    start_date: datetime.date = datetime.date(2020, 1, 1),
    end_date: datetime.date = datetime.date(2023, 12, 31),
) -> pd.DataFrame:
    """Generate mock daily surface radiation for corrosion support.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.
        start_date: Start date.
        end_date: End date.

    Returns:
        DataFrame with h3_index_res9, date, radiation_wm2.
    """
    seed = mock_cfg.seed + 6000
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
        rad_field = generate_correlated_field(
            lats, lons, seed=day_seed, correlation_length_deg=0.12,
        )

        for i in range(n_cells):
            rad_val = scale_field(
                np.array([rad_field[i]]),
                mock_cfg.radiation_range_wm2[0],
                mock_cfg.radiation_range_wm2[0]
                + (mock_cfg.radiation_range_wm2[1] - mock_cfg.radiation_range_wm2[0]) * summer_factor,
            )[0]
            records.append({
                "h3_index_res9": h3_indices[i],
                "date": date,
                "radiation_wm2": round(float(rad_val), 1),
            })

    return pd.DataFrame(records)


def generate_mock_coastal_layers(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: CorrosionMockConfig,
) -> dict[str, pd.DataFrame]:
    """Generate mock coastal and marine exposure layers.

    Distance-to-coast is approximated from longitude in RI (east = closer).
    Marine exposure, salt spray, and open-water adjacency are derived from
    distance-to-coast with exponential decay functions.

    Args:
        grid: Domain grid.
        config: Domain configuration.
        mock_cfg: Corrosion mock parameters.

    Returns:
        Dict with keys 'distance_to_coast', 'marine_exposure',
        'salt_spray', 'open_water_adjacency'.
    """
    seed = mock_cfg.seed + 7000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n_cells = len(grid)
    h3_indices = grid["h3_index_res9"].values

    # RI: eastern coast; approximate distance from max longitude
    lon_max = lons.max()
    # Rough conversion: 1 degree longitude ~ 85 km at ~41.5N
    dist_km = (lon_max - lons) * 85.0
    # Add noise from correlated field
    noise_field = generate_correlated_field(
        lats, lons, seed=seed, correlation_length_deg=0.06,
    )
    dist_km = np.clip(dist_km + (noise_field - 0.5) * 5.0, 0.1, mock_cfg.max_coast_distance_km)

    # Marine exposure: exponential decay from coast
    marine_exposure = np.exp(-0.15 * dist_km)
    marine_exposure = np.clip(marine_exposure, 0, 1)

    # Salt spray: sharper decay
    salt_spray = np.exp(-0.3 * dist_km)
    salt_spray = np.clip(salt_spray, 0, 1)

    # Open water adjacency: influence within a few km
    open_water = np.exp(-dist_km / 5.0)
    open_water = np.clip(open_water, 0, 1)

    return {
        "distance_to_coast": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "distance_to_coast_km": np.round(dist_km, 3),
        }),
        "marine_exposure": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "marine_exposure_index": np.round(marine_exposure, 4),
        }),
        "salt_spray": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "salt_spray_index": np.round(salt_spray, 4),
        }),
        "open_water_adjacency": pd.DataFrame({
            "h3_index_res9": h3_indices,
            "open_water_adjacency_index": np.round(open_water, 4),
        }),
    }
