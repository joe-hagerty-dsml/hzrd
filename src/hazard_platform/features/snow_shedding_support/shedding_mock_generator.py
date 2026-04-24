"""Mock data generators for snow shedding support precursor data.

When upstream hazard outputs or real observations are unavailable, these
generators produce physically plausible, spatially correlated, seasonally
modulated synthetic data for the full shedding support framework.

All tables are daily at H3 res 9 and are explicitly flagged as mock.
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.snow_shedding_support.config import SheddingMockConfig
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)


# ───────────────────────────────────────────────────────────────────────────
# Forcing generators
# ───────────────────────────────────────────────────────────────────────────


def generate_mock_temperature(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: SheddingMockConfig,
    start_date: datetime.date,
    end_date: datetime.date,
) -> dict[str, pd.DataFrame]:
    """Generate daily min/max/mean temperature with spatial + seasonal signal.

    Args:
        grid: Canonical H3 grid (must contain ``h3_index_res9``, ``centroid_lat``,
            ``centroid_lon``).
        config: Active domain config (unused here but present for signature parity).
        mock_cfg: Shedding-specific mock config controlling ranges and seed.
        start_date: Inclusive start date.
        end_date: Inclusive end date.

    Returns:
        Dict with keys ``"min"``, ``"max"``, ``"mean"`` — each a DataFrame with
        columns ``h3_index_res9, date, temperature_<m>_c``.
    """
    seed = mock_cfg.seed + 1000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values

    mi, ma, me = [], [], []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        seasonal = (
            mock_cfg.temperature_mean_annual_c
            + mock_cfg.temperature_seasonal_amplitude_c
            * np.cos(2 * np.pi * (doy - 200) / 365)
        )
        spat = generate_correlated_field(lats, lons, seed=seed + di * 7,
                                         correlation_length_deg=0.15)
        diurnal = generate_correlated_field(lats, lons, seed=seed + di * 7 + 1,
                                            correlation_length_deg=0.10)
        for i in range(n):
            tm = seasonal + (spat[i] - 0.5) * 4
            diu = scale_field(np.array([diurnal[i]]), 3.0, 15.0)[0]
            tl = max(mock_cfg.temperature_min_range_c[0], tm - diu / 2)
            th = min(mock_cfg.temperature_max_range_c[1], tm + diu / 2)
            mi.append({"h3_index_res9": h3[i], "date": d,
                       "temperature_min_c": round(float(tl), 1)})
            ma.append({"h3_index_res9": h3[i], "date": d,
                       "temperature_max_c": round(float(th), 1)})
            me.append({"h3_index_res9": h3[i], "date": d,
                       "temperature_mean_c": round(float((tl + th) / 2), 1)})

    return {
        "min": pd.DataFrame(mi),
        "max": pd.DataFrame(ma),
        "mean": pd.DataFrame(me),
    }


def generate_mock_radiation(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SheddingMockConfig,
    start_date: datetime.date, end_date: datetime.date,
) -> pd.DataFrame:
    """Generate daily downwelling shortwave radiation with summer peak.

    Returns a DataFrame with ``h3_index_res9, date, radiation_wm2``.
    """
    seed = mock_cfg.seed + 2000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    lo, hi = mock_cfg.radiation_range_wm2
    recs = []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        sf = 0.5 * (1 - np.cos(2 * np.pi * (doy - 172) / 365))  # peaks solstice
        field = generate_correlated_field(lats, lons, seed=seed + di * 11,
                                          correlation_length_deg=0.12)
        for i in range(n):
            r = scale_field(np.array([field[i]]), lo, lo + (hi - lo) * sf)[0]
            recs.append({"h3_index_res9": h3[i], "date": d,
                         "radiation_wm2": round(float(r), 1)})
    return pd.DataFrame(recs)


def generate_mock_wind(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SheddingMockConfig,
    start_date: datetime.date, end_date: datetime.date,
) -> dict[str, pd.DataFrame]:
    """Generate daily wind speed and direction plus a cell-level gust factor.

    Returns:
        Dict with keys ``"speed"``, ``"direction"``, ``"gust_factor"``.
    """
    seed = mock_cfg.seed + 3000
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    lo, hi = mock_cfg.wind_range_mps
    gf_lo, gf_hi = mock_cfg.gust_factor_range

    spd, direction = [], []
    for di, d in enumerate(dates):
        field = generate_correlated_field(lats, lons, seed=seed + di * 7,
                                          correlation_length_deg=0.12)
        for i in range(n):
            s = scale_field(np.array([field[i]]), lo, hi)[0]
            spd.append({"h3_index_res9": h3[i], "date": d,
                        "wind_speed_mps": round(float(s), 2)})
            direction.append({"h3_index_res9": h3[i], "date": d,
                              "wind_direction_deg": round(float(rng.uniform(0, 360)), 1)})

    # Per-cell gust factor (roughness-driven) — static across time
    gust_field = generate_correlated_field(lats, lons, seed=seed + 99,
                                           correlation_length_deg=0.20)
    gust_recs = []
    classes = ["smooth", "open", "rough", "very_rough", "urban"]
    for i in range(n):
        gf = scale_field(np.array([gust_field[i]]), gf_lo, gf_hi)[0]
        cls = classes[min(int(gust_field[i] * len(classes)), len(classes) - 1)]
        gust_recs.append({"h3_index_res9": h3[i],
                          "roughness_class": cls,
                          "gust_factor": round(float(gf), 3)})

    return {
        "speed": pd.DataFrame(spd),
        "direction": pd.DataFrame(direction),
        "gust_factor": pd.DataFrame(gust_recs),
    }


def generate_mock_humidity(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SheddingMockConfig,
    start_date: datetime.date, end_date: datetime.date,
) -> pd.DataFrame:
    """Generate daily relative humidity (mean/min/max)."""
    seed = mock_cfg.seed + 4000
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    lo, hi = mock_cfg.humidity_range_pct
    recs = []
    for di, d in enumerate(dates):
        field = generate_correlated_field(lats, lons, seed=seed + di * 11,
                                          correlation_length_deg=0.10)
        for i in range(n):
            mh = scale_field(np.array([field[i]]), lo, hi)[0]
            mn = max(lo, mh - 10)
            mx = min(hi, mh + 10)
            recs.append({
                "h3_index_res9": h3[i], "date": d,
                "relative_humidity_mean_pct": round(float(mh), 1),
                "relative_humidity_min_pct": round(float(mn), 1),
                "relative_humidity_max_pct": round(float(mx), 1),
            })
    return pd.DataFrame(recs)


# ───────────────────────────────────────────────────────────────────────────
# Antecedent snow state
# ───────────────────────────────────────────────────────────────────────────


def generate_mock_antecedent_snow(
    grid: pd.DataFrame, config: DomainConfig, mock_cfg: SheddingMockConfig,
    start_date: datetime.date, end_date: datetime.date,
) -> pd.DataFrame:
    """Generate antecedent snow load + persistence proxy.

    Load follows a winter-peaked Gaussian in time plus spatial correlation.
    Persistence days increments while cold & loaded and decays otherwise.

    Returns:
        DataFrame with ``h3_index_res9, date, antecedent_snow_load_kg_m2,
        antecedent_persistence_days``.
    """
    seed = mock_cfg.seed + 5000
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    lo_load, hi_load = mock_cfg.load_range_kg_m2
    persistence = np.zeros(n, dtype=int)

    recs = []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        # Winter peak around Jan (doy 15), tapering by April
        winter = max(0.0, np.cos(2 * np.pi * (doy - 15) / 365))
        field = generate_correlated_field(lats, lons, seed=seed + di * 13,
                                          correlation_length_deg=0.15)
        for i in range(n):
            has_snow = rng.random() < (mock_cfg.antecedent_snow_probability * winter)
            if has_snow:
                load = scale_field(np.array([field[i]]), lo_load, hi_load)[0] * winter
                persistence[i] = min(persistence[i] + 1, mock_cfg.persistence_range_days[1])
            else:
                # Exponential decay of any leftover
                load = 0.0
                persistence[i] = max(0, persistence[i] - 1)
            recs.append({
                "h3_index_res9": h3[i], "date": d,
                "antecedent_snow_load_kg_m2": round(float(load), 2),
                "antecedent_persistence_days": int(persistence[i]),
            })
    return pd.DataFrame(recs)


def generate_mock_radial_snow_baseline(
    antecedent_load: pd.DataFrame,
    load_max_kg_m2: float = 40.0,
) -> pd.DataFrame:
    """Derive a [0,1] radial snow baseline proxy from the antecedent load.

    Used as input when the upstream wet-snow hazard model is unavailable.
    """
    df = antecedent_load[["h3_index_res9", "date",
                          "antecedent_snow_load_kg_m2",
                          "antecedent_persistence_days"]].copy()
    df["radial_snow_baseline"] = (
        df["antecedent_snow_load_kg_m2"].clip(lower=0.0) / max(load_max_kg_m2, 1e-10)
    ).clip(0.0, 1.0).round(4)
    return df[[
        "h3_index_res9", "date", "radial_snow_baseline",
        "antecedent_persistence_days",
    ]]


def generate_mock_snow_density(
    temperature_mean: pd.DataFrame,
    humidity: pd.DataFrame,
    rho_min_kg_m3: float = 50.0,
    rho_max_kg_m3: float = 400.0,
    t_ref_c: float = 0.0,
    t_sigma_c: float = 5.0,
) -> pd.DataFrame:
    """Derive a daily snow density proxy from temperature and humidity.

    Higher density near freezing + high humidity (wet/heavy snow regime).
    """
    merged = temperature_mean.merge(humidity, on=["h3_index_res9", "date"])
    t = merged["temperature_mean_c"].values
    rh = merged["relative_humidity_mean_pct"].values
    t_factor = np.exp(-0.5 * ((t - t_ref_c) / t_sigma_c) ** 2)
    rh_factor = np.clip(rh / 100.0, 0.0, 1.0)
    rho = rho_min_kg_m3 + (rho_max_kg_m3 - rho_min_kg_m3) * t_factor * rh_factor
    merged["snow_density_kg_m3"] = np.round(np.clip(rho, rho_min_kg_m3, rho_max_kg_m3), 1)
    return merged[["h3_index_res9", "date", "snow_density_kg_m3"]]
