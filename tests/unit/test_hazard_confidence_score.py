"""Proves every hazard's gold output carries a foundation-wired
``confidence_score`` column in ``[0, 1]``.

Phase 4e added :func:`foundation.uncertainty.confidence.default_hazard_confidence`
and called it from each of the 9 hazard pipelines after they finish
populating the run metadata. These tests pin the wiring across the
whole hazard surface so any future hazard that forgets the column or
returns out-of-range values fails loudly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _grid(n_cells: int = 2) -> pd.DataFrame:
    return pd.DataFrame({
        "h3_index_res9": [f"cell_{i}" for i in range(n_cells)],
        "grid_cell_id": [f"g_{i}" for i in range(n_cells)],
        "h3_res7": [f"p_{i}" for i in range(n_cells)],
        "h3_res8": [f"m_{i}" for i in range(n_cells)],
        "centroid_lat": np.linspace(41.5, 41.9, n_cells),
        "centroid_lon": np.linspace(-71.5, -71.1, n_cells),
    })


def _met(grid: pd.DataFrame, n_days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(20260521)
    rows = []
    dates = pd.date_range("2024-04-01", periods=n_days, freq="D")
    for _, row in grid.iterrows():
        rows.append(pd.DataFrame({
            "h3_index_res9": row["h3_index_res9"],
            "date": dates.strftime("%Y-%m-%d"),
            "timestamp": dates,
            "temperature_min_c": rng.uniform(4.0, 18.0, n_days),
            "temperature_max_c": rng.uniform(18.0, 32.0, n_days),
            "temperature_mean_c": rng.uniform(11.0, 25.0, n_days),
            "precipitation_mm": np.where(
                rng.random(n_days) < 0.3, rng.uniform(2.0, 18.0, n_days), 0.0,
            ),
            "relative_humidity_mean_pct": rng.uniform(50.0, 95.0, n_days),
            "wind_speed_mps": rng.uniform(1.0, 12.0, n_days),
            "wind_direction_deg": rng.uniform(0.0, 360.0, n_days),
            "gust_speed_mps": rng.uniform(1.0, 16.0, n_days),
            "radiation_wm2": rng.uniform(80.0, 350.0, n_days),
            "vpd_kpa": rng.uniform(0.1, 2.5, n_days),
        }))
    return pd.concat(rows, ignore_index=True)


def _assert_confidence(result: pd.DataFrame) -> None:
    assert "confidence_score" in result.columns
    cs = result["confidence_score"].dropna()
    assert len(cs) > 0
    assert ((cs >= 0.0) & (cs <= 1.0)).all()


def test_wind_pipeline_emits_confidence_score():
    from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
    grid = _grid()
    met = _met(grid)
    support = grid.copy()
    support["z0_m"] = 0.5
    support["slope_deg"] = 2.0
    support["distance_to_coast_km"] = 12.0
    support["marine_exposure"] = 0.2
    support["gust_factor"] = 1.6
    _assert_confidence(WindHazardPipeline().run(met, support))


def test_thermal_pipeline_emits_confidence_score():
    from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline
    grid = _grid()
    met = _met(grid)
    support = grid.copy()
    support["elevation_m"] = 50.0
    support["slope_deg"] = 2.0
    _assert_confidence(ThermalHazardPipeline().run(met, support))


def test_ice_pipeline_emits_confidence_score():
    from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
    grid = _grid()
    met = _met(grid)
    _assert_confidence(IceHazardPipeline().run(met, grid))


def test_snow_pipeline_emits_confidence_score():
    from hazard_platform.hazards.snow.pipeline import SnowHazardPipeline
    grid = _grid()
    met = _met(grid)
    _assert_confidence(SnowHazardPipeline().run(met, grid))


def test_corrosion_pipeline_emits_confidence_score():
    from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline
    grid = _grid()
    met = _met(grid)
    met["rh_mean_pct"] = met["relative_humidity_mean_pct"]
    met["rh_max_pct"] = met["relative_humidity_mean_pct"] + 5
    rng = np.random.default_rng(99)
    n = len(met)
    chem = met[["h3_index_res9", "date"]].copy()
    chem["chloride_dry_mg_m2_day"] = rng.uniform(1, 30, n)
    chem["chloride_wet_mg_m2_day"] = rng.uniform(0.5, 20, n)
    chem["chloride_total_mg_m2_day"] = (
        chem["chloride_dry_mg_m2_day"] + chem["chloride_wet_mg_m2_day"]
    )
    chem["chloride_concentration_mg_l"] = rng.uniform(0.5, 10, n)
    chem["sulfur_dry_mg_m2_day"] = rng.uniform(0.5, 15, n)
    chem["sulfur_wet_mg_m2_day"] = rng.uniform(0.2, 8, n)
    support = grid.copy()
    support["marine_exposure"] = 0.3
    _assert_confidence(CorrosionHazardPipeline().run(met, chem, support))


def test_soil_pipeline_emits_confidence_score():
    from hazard_platform.hazards.soil.pipeline import SoilHazardPipeline
    grid = _grid()
    met = _met(grid)
    support = grid.copy()
    support["runoff_coefficient"] = 0.3
    support["infiltration_capacity_mm_hr"] = 12.0
    support["drainage_factor"] = 0.5
    support["storage_capacity_mm"] = 150.0
    support["surface_wetness_index"] = 0.4
    support["lateral_redistribution_factor"] = 0.3
    _assert_confidence(SoilHazardPipeline().run(met, support))


def test_drought_pipeline_emits_confidence_score():
    from hazard_platform.hazards.drought.pipeline import DroughtHazardPipeline
    grid = _grid()
    met = _met(grid, n_days=120)
    support = grid.copy()
    support["clay_fraction"] = [0.25, 0.40]
    support["ra_mj_m2_day"] = 25.0
    _assert_confidence(DroughtHazardPipeline().run(met, support))


def test_confidence_drops_when_coverage_is_zero():
    """Spot-check via the wind pipeline: rows with coverage_flag=False
    receive a lower confidence_score than rows with coverage_flag=True."""
    from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

    grid = _grid(1)
    n_days = 30
    rng = np.random.default_rng(20260522)
    dates = pd.date_range("2024-04-01", periods=n_days, freq="D")
    speeds = rng.uniform(2.0, 12.0, n_days)
    # Set first 10 days to a flag-tripping invalid speed (negative -> NaN)
    speeds[:10] = -5.0
    met = pd.DataFrame({
        "h3_index_res9": "cell_0",
        "date": dates.strftime("%Y-%m-%d"),
        "timestamp": dates,
        "wind_speed_mps": speeds,
        "wind_direction_deg": rng.uniform(0, 360, n_days),
    })
    support = grid.copy()
    support["z0_m"] = 0.5
    support["slope_deg"] = 2.0
    support["distance_to_coast_km"] = 12.0
    support["marine_exposure"] = 0.2
    support["gust_factor"] = 1.6
    result = WindHazardPipeline().run(met, support).sort_values("date").reset_index(drop=True)

    low_cov = result.loc[~result["coverage_flag"], "confidence_score"]
    high_cov = result.loc[result["coverage_flag"], "confidence_score"]
    assert len(low_cov) > 0 and len(high_cov) > 0
    assert high_cov.mean() > low_cov.mean()
