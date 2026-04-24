"""Tests for the atmospheric corrosion hazard pipeline orchestrator."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.corrosion.config import CorrosionHazardModelConfig
from hazard_platform.hazards.corrosion.pipeline import CorrosionHazardPipeline


@pytest.fixture
def config():
    return CorrosionHazardModelConfig()


@pytest.fixture
def met_df():
    """Small 2-cell, 30-day meteorological dataset."""
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    rng = np.random.default_rng(42)
    records = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            records.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "relative_humidity_mean_pct": rng.uniform(50, 95),
                "relative_humidity_max_pct": rng.uniform(70, 100),
                "precipitation_mm": rng.choice([0.0] * 5 + [rng.uniform(1, 30)]),
                "temperature_mean_c": 5 + rng.uniform(-5, 10),
            })
    return pd.DataFrame(records)


@pytest.fixture
def chem_df():
    """Small chemistry dataset matching met_df."""
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    rng = np.random.default_rng(43)
    records = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            records.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "chloride_dry_mg_m2_day": rng.uniform(1, 30),
                "chloride_wet_mg_m2_day": rng.uniform(0.5, 15),
                "chloride_total_mg_m2_day": rng.uniform(2, 40),
                "chloride_concentration_mg_l": rng.uniform(0.1, 10),
                "sulfur_dry_mg_m2_day": rng.uniform(0.5, 10),
                "sulfur_nitrogen_wet_mg_m2_day": rng.uniform(0.2, 5),
            })
    return pd.DataFrame(records)


@pytest.fixture
def support_df():
    """Support data for 2 cells."""
    return pd.DataFrame({
        "h3_index_res9": ["cell_a", "cell_b"],
        "marine_exposure_index": [0.8, 0.1],
        "h3_res7": ["parent_a", "parent_b"],
        "h3_res8": ["mid_a", "mid_b"],
        "centroid_lat": [41.7, 41.8],
        "centroid_lon": [-71.4, -71.3],
    })


class TestCorrosionHazardPipeline:
    def test_produces_output(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        assert len(result) > 0
        assert len(result) == 60  # 2 cells × 30 days

    def test_hazard_index_bounded(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        assert (result["corrosion_hazard_index"] > 0).all()
        assert (result["corrosion_hazard_index"] < 1).all()

    def test_tow_bounded(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        assert (result["time_of_wetness"] >= 0).all()
        assert (result["time_of_wetness"] <= 1).all()

    def test_loadings_nonneg(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        assert (result["chloride_loading"] >= 0).all()
        assert (result["sulfur_loading"] >= 0).all()
        assert (result["marine_chloride_loading"] >= 0).all()

    def test_corrosion_baseline_nonneg(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        assert (result["corrosion_baseline"] >= 0).all()

    def test_marine_cell_higher_chloride(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        marine_cl_a = result[result["h3_index_res9"] == "cell_a"]["marine_chloride_loading"].mean()
        marine_cl_b = result[result["h3_index_res9"] == "cell_b"]["marine_chloride_loading"].mean()
        # cell_a has marine_exposure=0.8, cell_b has 0.1
        assert marine_cl_a > marine_cl_b

    def test_output_columns(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        expected = {
            "h3_index_res9", "date", "chloride_loading", "sulfur_loading",
            "marine_chloride_loading", "time_of_wetness", "wet_dry_cycles",
            "temperature_factor", "corrosion_baseline",
            "cumulative_corrosion_exposure_30d",
            "cumulative_corrosion_exposure_90d",
            "cumulative_corrosion_exposure_365d",
            "chronic_corrosion_functional",
            "corrosion_anomaly", "corrosion_percentile",
            "corrosion_hazard_index",
            "model_version", "run_id",
        }
        assert expected.issubset(set(result.columns))

    def test_metadata_present(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, chem_df, support_df)
        assert (result["model_version"] == "1.0.0").all()
        assert result["run_id"].nunique() == 1
        assert (result["source_forcing"] == "historical").all()

    def test_forecast_mode(self, config, met_df, chem_df, support_df):
        pipeline = CorrosionHazardPipeline(config)
        # Rename columns to forecast-style
        forecast_met = met_df.rename(columns={
            "precipitation_mm": "forecast_precipitation_mm",
            "temperature_mean_c": "forecast_temperature_mean_c",
            "relative_humidity_mean_pct": "forecast_humidity_pct",
            "date": "forecast_valid_time",
        })
        result = pipeline.run_forecast(forecast_met, chem_df, support_df)
        assert len(result) > 0
        assert (result["source_forcing"] == "forecast").all()

    def test_empty_chem_handled(self, config, met_df, support_df):
        """Pipeline should handle missing chemistry gracefully."""
        empty_chem = pd.DataFrame(columns=[
            "h3_index_res9", "date",
        ])
        pipeline = CorrosionHazardPipeline(config)
        result = pipeline.run(met_df, empty_chem, support_df)
        assert len(result) > 0
        # With no chemistry, chloride loading should be zero
        assert (result["chloride_loading"] == 0).all()
