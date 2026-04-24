"""End-to-end tests for the Line Slap Support Model (Section 5H)."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseSupportConfig,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_support_builder import (  # noqa: E501
    DynamicReleaseSupportPipeline,
)
from hazard_platform.features.line_slap_support.config import LineSlapModelConfig
from hazard_platform.features.line_slap_support.line_slap_forecast import (
    LineSlapForecastPropagator,
)
from hazard_platform.features.line_slap_support.line_slap_pipeline import (
    LineSlapSupportPipeline,
)
from hazard_platform.features.line_slap_support.line_slap_validation import (
    report_to_qa_frame, validate_line_slap_model_output,
)


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def domain_config():
    from hazard_platform.config.models import (
        BoundingBox, CoastMockConfig, DomainConfig, LandcoverMockConfig,
        MarineMockConfig, MockConfig, SoilsMockConfig, TerrainMockConfig,
    )
    return DomainConfig(
        name="rhode_island", state_fips="44",
        bounding_box=BoundingBox(min_lon=-71.9, max_lon=-71.1,
                                 min_lat=41.1, max_lat=42.0),
        mock=MockConfig(seed=42,
            terrain=TerrainMockConfig(elevation_range_m=(0, 250),
                                       mean_elevation_m=60),
            soils=SoilsMockConfig(dominant_textures=["loam"],
                                   drainage_classes=["well_drained"]),
            landcover=LandcoverMockConfig(nlcd_classes=[11, 21, 41]),
            coast=CoastMockConfig(max_distance_km=60),
            marine=MarineMockConfig(wave_height_range_m=(0, 3),
                                     surge_height_range_m=(0, 2)),
        ),
    )


@pytest.fixture
def support_df():
    return pd.DataFrame({
        "h3_index_res9": ["892a100d003ffff", "892a100d007ffff"],
        "grid_cell_id":  ["g4k_385_1288", "g4k_386_1289"],
        "h3_res7":       ["892a100ffff", "892a100ffff"],
        "h3_res8":       ["892a100d0ffff", "892a100d0ffff"],
        "centroid_lat":  [41.7, 41.75],
        "centroid_lon":  [-71.4, -71.3],
    })


@pytest.fixture
def precursors(domain_config, support_df):
    """Run the 5G precursor pipeline once."""
    pipe = DynamicReleaseSupportPipeline(
        domain_config, DynamicReleaseSupportConfig(),
    )
    return pipe.run(support_df, datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 10))


@pytest.fixture
def model_output(precursors, support_df):
    pipe = LineSlapSupportPipeline(LineSlapModelConfig())
    return pipe.run(precursors, support_df, source_forcing="historical")


# ── Pipeline output ─────────────────────────────────────────────────────────


class TestPipelineOutput:
    def test_row_count(self, model_output):
        assert len(model_output) == 20  # 2 cells × 10 days

    def test_required_columns(self, model_output):
        required = {
            "h3_index_res9", "grid_cell_id", "date", "timestamp",
            "antecedent_ice_state", "antecedent_snow_state",
            "recent_release_support", "release_transition_support",
            "asymmetric_loading_support", "dynamic_excitation_support",
            "rebound_opportunity_support",
            "line_slap_baseline", "line_slap_probability",
            "line_slap_intensity",
            "cumulative_line_slap_opportunity_3d",
            "cumulative_line_slap_opportunity_7d",
            "cumulative_line_slap_opportunity_30d",
            "chronic_line_slap_functional", "line_slap_exceedance_count_7d",
            "line_slap_anomaly", "line_slap_percentile",
            "line_slap_support_index",
            "source_forcing", "model_version", "run_id", "processing_timestamp",
        }
        assert required.issubset(set(model_output.columns))

    def test_probability_bounded(self, model_output):
        v = model_output["line_slap_probability"].dropna()
        assert (v >= 0).all() and (v <= 1).all()

    def test_intensity_bounded(self, model_output):
        v = model_output["line_slap_intensity"].dropna()
        assert (v >= 0).all() and (v <= 1).all()

    def test_index_bounded(self, model_output):
        v = model_output["line_slap_support_index"].dropna()
        assert (v >= 0).all() and (v <= 1).all()

    def test_chronic_monotonic_per_cell(self, model_output):
        for cell, g in model_output.sort_values(["h3_index_res9", "date"]
                                                 ).groupby("h3_index_res9"):
            d = g["chronic_line_slap_functional"].values
            assert all(d[i] <= d[i + 1] + 1e-9 for i in range(len(d) - 1))

    def test_metadata(self, model_output):
        assert (model_output["model_version"] == "1.0.0").all()
        assert model_output["run_id"].nunique() == 1
        assert (model_output["source_forcing"] == "historical").all()


# ── Validation ──────────────────────────────────────────────────────────────


class TestValidation:
    def test_report_passes(self, model_output):
        rep = validate_line_slap_model_output(model_output)
        assert rep.passed, f"validation failed: {rep.summary}"

    def test_qa_frame_shape(self, model_output):
        rep = validate_line_slap_model_output(model_output)
        frame = report_to_qa_frame(rep)
        for col in ("table_name", "check_name", "passed", "message",
                     "row_count", "run_timestamp"):
            assert col in frame.columns


# ── Forecast propagation ────────────────────────────────────────────────────


class TestForecastPropagation:
    def test_short_term_fills_forecast_times(self, precursors, support_df):
        prop = LineSlapForecastPropagator(LineSlapModelConfig())
        ice_latest = (
            precursors["ice_hazard"].sort_values("date")
            .groupby("h3_index_res9", as_index=False).tail(1)
        )
        snow_latest = (
            precursors["snow_hazard"].sort_values("date")
            .groupby("h3_index_res9", as_index=False).tail(1)
        )
        out = prop.run_short_term(
            precursors, support_df,
            initial_ice=ice_latest, initial_snow=snow_latest,
            horizon_days=5,
        )
        assert (out["source_forcing"] == "forecast").all()
        assert out["forecast_issue_time"].notna().all()
        assert out["forecast_valid_time"].notna().all()
        assert out["forecast_horizon_hours"].notna().all()

    def test_medium_term_ensemble(self, precursors, support_df):
        prop = LineSlapForecastPropagator(LineSlapModelConfig())
        mean_df, exc_df = prop.run_medium_term(
            [precursors, precursors, precursors], support_df,
        )
        assert "line_slap_support_index_mean" in mean_df.columns
        thresholds = len(LineSlapModelConfig().forecast.ensemble_exceedance_thresholds)
        assert len(exc_df) == len(mean_df) * thresholds

    def test_long_term_monthly(self, precursors, support_df):
        prop = LineSlapForecastPropagator(LineSlapModelConfig())
        env = prop.run_long_term(precursors, support_df, aggregation="monthly")
        for col in ("h3_index_res9", "period_value", "period_type",
                     "mean_index", "p90_index", "p99_index"):
            assert col in env.columns
        assert (env["period_type"] == "monthly").all()

    def test_long_term_seasonal(self, precursors, support_df):
        prop = LineSlapForecastPropagator(LineSlapModelConfig())
        env = prop.run_long_term(precursors, support_df, aggregation="seasonal")
        assert set(env["period_value"]).issubset(
            {"winter", "spring", "summer", "fall"})


# ── Config flexibility ──────────────────────────────────────────────────────


class TestConfigFlexibility:
    def test_recompute_baseline(self, precursors, support_df):
        cfg = LineSlapModelConfig()
        cfg.baseline.recompute = True
        pipe = LineSlapSupportPipeline(cfg)
        out = pipe.run(precursors, support_df)
        v = out["line_slap_baseline"].dropna()
        assert (v >= 0).all() and (v <= 1).all()

    def test_saturation_normalization(self, precursors, support_df):
        cfg = LineSlapModelConfig()
        cfg.intensity.load_normalization = "saturation"
        cfg.intensity.load_saturation = 1.5
        pipe = LineSlapSupportPipeline(cfg)
        out = pipe.run(precursors, support_df)
        v = out["line_slap_intensity"].dropna()
        assert (v >= 0).all() and (v <= 1).all()

    def test_unknown_normalization_raises(self, precursors, support_df):
        cfg = LineSlapModelConfig()
        cfg.intensity.load_normalization = "bogus"
        pipe = LineSlapSupportPipeline(cfg)
        with pytest.raises(ValueError):
            pipe.run(precursors, support_df)
