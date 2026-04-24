"""Mock generators for antecedent ice / snow / shedding state.

Used only when the real upstream hazard outputs
(``gold.grid_daily_ice``, ``gold.grid_daily_snow``,
``gold.grid_daily_snow_shedding_support``) are unavailable at run time.

Every mock frame carries an ``_is_mock=True`` provenance flag (applied by
the orchestrator when it writes to Delta).
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from hazard_platform.config.models import DomainConfig
from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseMockConfig,
)
from hazard_platform.mock._fields import generate_correlated_field, scale_field
from hazard_platform.temporal.harmonize import generate_daily_range

logger = logging.getLogger(__name__)


def generate_mock_ice_state(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: DynamicReleaseMockConfig,
    start_date: datetime.date,
    end_date: datetime.date,
) -> pd.DataFrame:
    """Produce a minimal ``gold.grid_daily_ice``-like frame.

    Returns:
        DataFrame with ``h3_index_res9, date, ice_hazard_index,
        icing_baseline`` (winter-biased spatial correlation).
    """
    seed = mock_cfg.seed + 100
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    recs = []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        winter = max(0.0, np.cos(2 * np.pi * (doy - 15) / 365))
        field = generate_correlated_field(lats, lons, seed=seed + di * 5,
                                          correlation_length_deg=0.15)
        for i in range(n):
            score = float(field[i]) * winter
            hazard = float(np.clip(score * mock_cfg.ice_hazard_probability
                                    + 0.05 * winter, 0.0, 1.0))
            baseline = float(np.clip(score * 0.9, 0.0, 1.0))
            recs.append({
                "h3_index_res9": h3[i], "date": d,
                "ice_hazard_index": round(hazard, 4),
                "icing_baseline": round(baseline, 4),
            })
    return pd.DataFrame(recs)


def generate_mock_snow_state(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: DynamicReleaseMockConfig,
    start_date: datetime.date,
    end_date: datetime.date,
) -> pd.DataFrame:
    """Produce a minimal ``gold.grid_daily_snow``-like frame.

    Returns:
        DataFrame with ``h3_index_res9, date, snow_hazard_index,
        snow_baseline``.
    """
    seed = mock_cfg.seed + 200
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    recs = []
    for di, d in enumerate(dates):
        doy = d.timetuple().tm_yday
        winter = max(0.0, np.cos(2 * np.pi * (doy - 15) / 365))
        field = generate_correlated_field(lats, lons, seed=seed + di * 7,
                                          correlation_length_deg=0.15)
        for i in range(n):
            score = float(field[i]) * winter
            hazard = float(np.clip(score * mock_cfg.snow_hazard_probability
                                    + 0.05 * winter, 0.0, 1.0))
            baseline = float(np.clip(score * 0.9, 0.0, 1.0))
            recs.append({
                "h3_index_res9": h3[i], "date": d,
                "snow_hazard_index": round(hazard, 4),
                "snow_baseline": round(baseline, 4),
            })
    return pd.DataFrame(recs)


def generate_mock_shedding_state(
    grid: pd.DataFrame,
    config: DomainConfig,
    mock_cfg: DynamicReleaseMockConfig,
    start_date: datetime.date,
    end_date: datetime.date,
) -> pd.DataFrame:
    """Produce a minimal ``gold.grid_daily_snow_shedding_support``-like frame.

    Returns:
        DataFrame with ``h3_index_res9, date, shedding_probability,
        shedding_intensity, snow_shedding_support_index``.
    """
    seed = mock_cfg.seed + 300
    rng = np.random.default_rng(seed)
    lats = grid["centroid_lat"].values
    lons = grid["centroid_lon"].values
    n = len(grid)
    dates = generate_daily_range(start_date, end_date)
    h3 = grid["h3_index_res9"].values
    recs = []
    for di, d in enumerate(dates):
        field = generate_correlated_field(lats, lons, seed=seed + di * 9,
                                          correlation_length_deg=0.12)
        for i in range(n):
            base = float(field[i])
            prob = float(np.clip(
                base * 2.0 * mock_cfg.shedding_probability_mean, 0.0, 1.0,
            ))
            inten = float(np.clip(prob * (0.4 + 0.6 * rng.random()) *
                                   mock_cfg.shedding_intensity_mean * 3.0, 0.0, 1.0))
            idx = float(np.clip(0.6 * prob + 0.4 * inten, 0.0, 1.0))
            recs.append({
                "h3_index_res9": h3[i], "date": d,
                "shedding_probability": round(prob, 4),
                "shedding_intensity": round(inten, 4),
                "snow_shedding_support_index": round(idx, 4),
            })
    return pd.DataFrame(recs)
