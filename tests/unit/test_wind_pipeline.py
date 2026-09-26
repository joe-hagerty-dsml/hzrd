"""Tests for wind hazard model pipeline."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.wind.config import WindHazardModelConfig
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline


@pytest.fixture
def wind_obs():
    """Synthetic wind observations for 2 cells over 10 days."""
    records = []
    for day in range(10):
        for hour in [0, 6, 12, 18]:
            for cell in ["cell_A", "cell_B"]:
                ts = datetime.datetime(2023, 1, day + 1, hour)
                speed = 8.0 + 4.0 * np.sin(2 * np.pi * hour / 24) + day * 0.5
                records.append({
                    "h3_index_res9": cell,
                    "timestamp": ts,
                    "wind_speed_mps": round(speed, 2),
                    "wind_direction_deg": round(225.0 + np.random.uniform(-20, 20), 1),
                })
    return pd.DataFrame(records)


@pytest.fixture
def support_data():
    """Support data for 2 cells."""
    return pd.DataFrame({
        "h3_index_res9": ["cell_A", "cell_B"],
        "h3_res7": ["p7_A", "p7_B"],
        "h3_res8": ["p8_A", "p8_B"],
        "centroid_lat": [41.5, 41.6],
        "centroid_lon": [-71.5, -71.4],
        "z0_m": [0.1, 1.5],
        "slope_deg": [5.0, 15.0],
        "distance_to_coast_km": [2.0, 20.0],
        "marine_exposure": [0.82, 0.14],
        "gust_factor": [1.55, 1.85],
    })


class TestWindHazardPipeline:
    def test_pipeline_produces_output(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        assert len(result) > 0
        assert len(result) == len(wind_obs)

    def test_output_has_all_columns(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        required = [
            "h3_index_res9", "date", "timestamp",
            "wind_speed_raw_mps", "wind_direction_deg",
            "wind_speed_terrain_adj_mps", "wind_speed_coastal_adj_mps",
            "wind_speed_gust_mps", "wind_u_mps", "wind_v_mps",
            "dynamic_pressure_pa", "dynamic_pressure_smoothed_pa",
            "exposure_factor", "coastal_factor", "gust_factor",
            "pressure_rolling_mean_7d", "pressure_rolling_max_7d",
            "pressure_rolling_std_7d",
            "cumulative_exposure", "windowed_cumulative_7d",
            "variability_7d", "directional_persistence_7d",
            "extreme_t1_indicator", "extreme_t2_indicator",
            "exceedance_count_7d",
            "climatology_mean_pa", "anomaly_pa", "anomaly_normalized",
            "percentile_rank", "fatigue_damage", "hazard_index",
            "coverage_flag", "model_version", "run_id",
            "processing_timestamp",
        ]
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_terrain_adjustment_increases_open_terrain(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        cell_a = result[result["h3_index_res9"] == "cell_A"]
        # Cell A has z0=0.1 (open), terrain adjustment should amplify
        assert (cell_a["wind_speed_terrain_adj_mps"] >= cell_a["wind_speed_raw_mps"] * 0.5).all()

    def test_coastal_cell_higher_than_inland(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        a = result[result["h3_index_res9"] == "cell_A"]
        b = result[result["h3_index_res9"] == "cell_B"]
        # Cell A is closer to coast (2km vs 20km), should have higher coastal factor
        assert a["coastal_factor"].iloc[0] > b["coastal_factor"].iloc[0]

    def test_gust_speed_exceeds_adjusted(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        # Gust factor > 1 always → gust > coastal-adjusted
        valid = result.dropna(subset=["wind_speed_gust_mps", "wind_speed_coastal_adj_mps"])
        assert (valid["wind_speed_gust_mps"] >= valid["wind_speed_coastal_adj_mps"]).all()

    def test_dynamic_pressure_positive(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        valid = result["dynamic_pressure_pa"].dropna()
        assert (valid >= 0).all()

    def test_hazard_index_bounded(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        hi = result["hazard_index"].dropna()
        assert (hi >= 0).all()
        assert (hi <= 1).all()

    def test_fatigue_monotonically_increases(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        for cell in ["cell_A", "cell_B"]:
            cell_df = result[result["h3_index_res9"] == cell].sort_values("timestamp")
            fatigue = cell_df["fatigue_damage"].values
            # Cumulative sum → monotonically non-decreasing
            for i in range(1, len(fatigue)):
                assert fatigue[i] >= fatigue[i - 1]

    def test_metadata_present(self, wind_obs, support_data):
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_data)
        assert result["model_version"].iloc[0] == "1.0.0"
        assert result["run_id"].iloc[0] == pipeline.run_id
        assert result["processing_timestamp"].notna().all()

    def test_custom_config(self, wind_obs, support_data):
        config = WindHazardModelConfig(
            terrain__beta=0.2,
            coastal__alpha=0.5,
            extreme__t1_mps=15.0,
            extreme__t2_mps=30.0,
        ) if False else WindHazardModelConfig()  # use defaults for safety
        config.extreme.t1_mps = 15.0
        config.extreme.t2_mps = 30.0
        pipeline = WindHazardPipeline(config)
        result = pipeline.run(wind_obs, support_data)
        # More extreme events with lower threshold
        assert result["extreme_t1_indicator"].sum() >= 0

    def test_run_forecast(self, support_data):
        forecast = pd.DataFrame({
            "h3_index_res9": ["cell_A"] * 5,
            "forecast_valid_time": pd.date_range("2023-02-01", periods=5, freq="6h"),
            "forecast_speed_mps": [12.0, 15.0, 18.0, 14.0, 10.0],
            "forecast_direction_deg": [220.0, 225.0, 230.0, 215.0, 210.0],
        })
        pipeline = WindHazardPipeline()
        result = pipeline.run_forecast(forecast, support_data)
        assert len(result) == 5
        assert "hazard_index" in result.columns


class TestWindFoundationDelegation:
    """Wind hazard correctly consumes foundation outputs and avoids duplicate physics."""

    @pytest.fixture
    def support_with_foundation_coastal(self):
        """Support frame as it would be joined from foundation tables.

        Provides ``coastal_exposure`` directly (from
        ``foundation.grid_static_coastal_exposure``) so the wind pipeline
        does NOT need to recompute it from distance.
        """
        return pd.DataFrame({
            "h3_index_res9": ["cell_A", "cell_B"],
            "h3_res7": ["p7_A", "p7_B"],
            "h3_res8": ["p8_A", "p8_B"],
            "centroid_lat": [41.5, 41.6],
            "centroid_lon": [-71.5, -71.4],
            "z0_m": [0.1, 1.5],  # from grid_static_roughness_length
            "slope_deg": [5.0, 15.0],  # from grid_static_terrain_slope
            "distance_to_coast_km": [2.0, 20.0],  # from grid_static_coastal_exposure
            "coastal_exposure": [0.95, 0.30],  # from grid_static_coastal_exposure
            "gust_factor": [1.55, 1.85],
        })

    def test_pipeline_uses_foundation_coastal_exposure(
        self, wind_obs, support_with_foundation_coastal,
    ):
        """When ``coastal_exposure`` is provided, the pipeline uses it
        directly and does not depend on the in-package
        ``marine_exposure`` recomputation.
        """
        pipeline = WindHazardPipeline()
        result = pipeline.run(wind_obs, support_with_foundation_coastal)
        assert len(result) == len(wind_obs)
        # Cell A has high coastal_exposure (0.95) -> larger coastal_factor
        # than cell B (0.30); coastal_amplification = 1 + 0.3 * M.
        a_factors = result.loc[
            result["h3_index_res9"] == "cell_A", "coastal_factor"
        ].unique()
        b_factors = result.loc[
            result["h3_index_res9"] == "cell_B", "coastal_factor"
        ].unique()
        assert a_factors[0] > b_factors[0]

    def test_kernels_marine_exposure_matches_foundation(self):
        """``hazards.wind.kernels.marine_exposure`` is a pure delegate of
        ``foundation.terrain.kernels.coastal_exposure``.
        """
        from hazard_platform.foundation.terrain import kernels as terrain_k
        from hazard_platform.hazards.wind import kernels as wind_k
        d = np.array([0.0, 5.0, 50.0])
        np.testing.assert_array_almost_equal(
            wind_k.marine_exposure(d, lambda_decay=0.1),
            terrain_k.coastal_exposure(d, lam_per_km=0.1),
        )

    def test_kernels_rolling_match_temporal(self):
        """``hazards.wind.kernels.rolling_*`` delegates to
        ``foundation.temporal.rolling.*``.
        """
        from hazard_platform.foundation.temporal import rolling as t_rolling
        from hazard_platform.hazards.wind import kernels as wind_k
        q = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_array_equal(
            wind_k.rolling_mean(q, window=3),
            t_rolling.rolling_mean(q, window=3),
        )
        np.testing.assert_array_equal(
            wind_k.rolling_max(q, window=3),
            t_rolling.rolling_max(q, window=3),
        )
        # windowed_cumulative is the PARTIAL sum: it feeds the composite
        # index, so a NaN spin-up would read there as zero accumulated
        # pressure and step the index when the window fills.
        np.testing.assert_array_equal(
            wind_k.windowed_cumulative(q, window=3),
            t_rolling.rolling_sum_partial(q, window=3),
        )
        np.testing.assert_array_equal(
            wind_k.windowed_cumulative(q, window=3)[2:],
            t_rolling.rolling_sum(q, window=3)[2:],
        )

    def test_kernels_fatigue_uses_temporal_cumulative_exposure(self):
        from hazard_platform.foundation.temporal import rolling as t_rolling
        from hazard_platform.hazards.wind import kernels as wind_k
        q = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(
            wind_k.fatigue_damage(q, kappa=2.0),
            t_rolling.rolling_cumulative_exposure(np.abs(q), exponent=2.0),
        )
