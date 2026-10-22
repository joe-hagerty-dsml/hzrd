"""Tests for the ice accretion hazard pipeline orchestrator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.ice.config import IceHazardModelConfig
from hazard_platform.hazards.ice.pipeline import IceHazardPipeline


@pytest.fixture
def config():
    return IceHazardModelConfig()


@pytest.fixture
def met_df():
    """2-cell, 60-day winter dataset for icing conditions."""
    dates = pd.date_range("2020-11-01", periods=60, freq="D")
    rng = np.random.default_rng(42)
    records = []
    for cell in ["cell_a", "cell_b"]:
        for d in dates:
            doy = d.timetuple().tm_yday
            seasonal = 10.5 + 13 * np.cos(2 * np.pi * (doy - 200) / 365)
            diurnal = rng.uniform(4, 12)
            records.append({
                "h3_index_res9": cell,
                "date": d.date(),
                "temperature_min_c": round(seasonal - diurnal / 2 + rng.normal(0, 2), 1),
                "temperature_max_c": round(seasonal + diurnal / 2 + rng.normal(0, 2), 1),
                "precipitation_mm": max(0, rng.exponential(3)) if rng.random() < 0.35 else 0,
                "relative_humidity_mean_pct": rng.uniform(55, 98),
                "wind_speed_mps": max(0.5, rng.normal(7, 3)),
            })
    return pd.DataFrame(records)


@pytest.fixture
def support_df():
    return pd.DataFrame({
        "h3_index_res9": ["cell_a", "cell_b"],
        "grid_cell_id": ["g4k_385_1288", "g4k_386_1289"],
        "h3_res7": ["pa", "pb"],
        "h3_res8": ["ma", "mb"],
        "centroid_lat": [41.7, 41.8],
        "centroid_lon": [-71.4, -71.3],
    })


class TestIceHazardPipeline:
    def test_produces_output(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        assert len(result) == 120  # 2 cells * 60 days

    def test_hazard_bounded(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        # ZERO IS A LEGITIMATE VALUE as of 2026-10-22. The index is now
        # the fraction of a fixed physical reference, so a day with no
        # icing reads as exactly 0.0 rather than the
        # sigmoid's 0.047, which said "a bit hazardous" about nothing
        # happening at all.
        assert (result["ice_hazard_index"] >= 0).all()
        assert (result["ice_hazard_index"] < 1).all()

    def test_freezing_opp_bounded(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        assert (result["freezing_opportunity"] >= 0).all()
        assert (result["freezing_opportunity"] <= 1).all()

    def test_icing_efficiency_bounded(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        assert (result["icing_efficiency"] >= 0).all()
        assert (result["icing_efficiency"] <= 1).all()

    def test_precip_nonneg(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        assert (result["precipitation"] >= 0).all()
        assert (result["near_freezing_precipitation"] >= 0).all()
        assert (result["liquid_equivalent_precipitation"] >= 0).all()

    def test_tmin_leq_tmax(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        assert (result["min_temperature"] <= result["max_temperature"]).all()

    def test_output_columns(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        expected = {
            "h3_index_res9", "grid_cell_id", "date",
            "freezing_opportunity", "near_freezing_precipitation",
            "wetness_retention", "icing_efficiency", "icing_baseline",
            "cumulative_icing_exposure_3d", "cumulative_icing_exposure_7d",
            "chronic_icing_functional", "icing_anomaly", "icing_percentile",
            "ice_hazard_index", "model_version", "run_id",
        }
        assert expected.issubset(set(result.columns))

    def test_metadata(self, config, met_df, support_df):
        result = IceHazardPipeline(config).run(met_df, support_df)
        assert (result["model_version"] == "1.0.0").all()
        assert result["run_id"].nunique() == 1

    def test_forecast_mode(self, config, met_df, support_df):
        forecast_met = met_df.rename(columns={
            "temperature_min_c": "forecast_temperature_min_c__skip",
            "temperature_max_c": "forecast_temperature_max_c__skip",
            "precipitation_mm": "forecast_precipitation_mm",
            "relative_humidity_mean_pct": "forecast_humidity_pct",
            "wind_speed_mps": "forecast_wind_speed_mps",
            "date": "forecast_valid_time",
        })
        # Provide temperature_mean_c for the Tmin/Tmax derivation fallback
        forecast_met["forecast_temperature_mean_c"] = (
            met_df["temperature_min_c"] + met_df["temperature_max_c"]
        ) / 2
        result = IceHazardPipeline(config).run_forecast(forecast_met, support_df)
        assert len(result) > 0
        assert (result["source_forcing"] == "forecast").all()
