"""Tests for the thermal stress hazard pipeline orchestrator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.thermal.config import ThermalHazardModelConfig
from hazard_platform.hazards.thermal.pipeline import ThermalHazardPipeline


@pytest.fixture
def config():
    return ThermalHazardModelConfig()


@pytest.fixture
def met_df():
    """2-cell, 30-day meteorological dataset."""
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    rng = np.random.default_rng(42)
    records = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            t_mean = seasonal + rng.uniform(-3, 3)
            diurnal = rng.uniform(4, 14)
            records.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "temperature_min_c": round(t_mean - diurnal / 2, 1),
                "temperature_max_c": round(t_mean + diurnal / 2, 1),
                "radiation_wm2": rng.uniform(50, 250),
                "vpd_kpa": rng.uniform(0.2, 3.0),
            })
    return pd.DataFrame(records)


@pytest.fixture
def support_df():
    return pd.DataFrame({
        "h3_index_res9": ["cell_a", "cell_b"],
        "grid_cell_id": ["g4k_385_1288", "g4k_386_1289"],
        "h3_res7": ["parent_a", "parent_b"],
        "h3_res8": ["mid_a", "mid_b"],
        "centroid_lat": [41.7, 41.8],
        "centroid_lon": [-71.4, -71.3],
    })


class TestThermalHazardPipeline:
    def test_produces_output(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert len(result) == 60  # 2 cells * 30 days

    def test_hazard_index_bounded(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["thermal_hazard_index"] > 0).all()
        assert (result["thermal_hazard_index"] < 1).all()

    def test_degree_days_nonneg(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["heating_degree_support"] >= 0).all()
        assert (result["cooling_degree_support"] >= 0).all()

    def test_diurnal_range_nonneg(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["diurnal_temperature_range"] >= 0).all()

    def test_tmin_leq_tmax(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["min_temperature"] <= result["max_temperature"]).all()

    def test_output_columns(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        expected = {
            "h3_index_res9", "grid_cell_id", "date",
            "min_temperature", "max_temperature", "mean_temperature",
            "diurnal_temperature_range", "heating_degree_support",
            "cooling_degree_support", "hot_day_indicator", "freeze_indicator",
            "solar_thermal_loading", "thermal_baseline",
            "cumulative_thermal_exposure_30d",
            "chronic_thermal_functional", "hot_day_count_30d",
            "freeze_day_count_30d", "temperature_anomaly",
            "temperature_percentile", "thermal_hazard_index",
            "model_version", "run_id",
        }
        assert expected.issubset(set(result.columns))

    def test_metadata(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert (result["model_version"] == "1.0.0").all()
        assert result["run_id"].nunique() == 1

    def test_forecast_mode(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        forecast_met = met_df.rename(columns={
            "temperature_min_c": "forecast_temperature_min_c",
            "temperature_max_c": "forecast_temperature_max_c",
            "radiation_wm2": "forecast_radiation_wm2",
            "vpd_kpa": "forecast_vpd_kpa",
            "date": "forecast_valid_time",
        })
        result = pipeline.run_forecast(forecast_met, support_df)
        assert len(result) > 0
        assert (result["source_forcing"] == "forecast").all()

    def test_grid_cell_id_present(self, config, met_df, support_df):
        pipeline = ThermalHazardPipeline(config)
        result = pipeline.run(met_df, support_df)
        assert "grid_cell_id" in result.columns
        assert (result[result["h3_index_res9"] == "cell_a"]["grid_cell_id"] == "g4k_385_1288").all()
