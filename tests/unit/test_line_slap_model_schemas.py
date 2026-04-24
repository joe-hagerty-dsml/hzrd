"""Tests for the line slap model gold output schema."""

from __future__ import annotations

import hazard_platform.features.line_slap_support.schemas  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestLineSlapModelSchema:
    def test_registered(self):
        assert "gold.grid_daily_line_slap_support" in list_schemas("gold")

    def test_spatial_fields(self):
        s = get_schema("gold", "grid_daily_line_slap_support")
        names = [f.name for f in s.fields]
        for field in ("h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
                       "centroid_lat", "centroid_lon"):
            assert field in names

    def test_core_support_fields(self):
        s = get_schema("gold", "grid_daily_line_slap_support")
        names = [f.name for f in s.fields]
        for field in ("antecedent_ice_state", "antecedent_snow_state",
                       "recent_release_support", "release_transition_support",
                       "asymmetric_loading_support",
                       "dynamic_excitation_support",
                       "rebound_opportunity_support",
                       "line_slap_baseline", "line_slap_probability",
                       "line_slap_intensity"):
            assert field in names, f"missing {field}"

    def test_temporal_feature_fields(self):
        s = get_schema("gold", "grid_daily_line_slap_support")
        names = [f.name for f in s.fields]
        for field in ("cumulative_line_slap_opportunity_3d",
                       "cumulative_line_slap_opportunity_7d",
                       "cumulative_line_slap_opportunity_30d",
                       "chronic_line_slap_functional",
                       "line_slap_exceedance_count_7d"):
            assert field in names

    def test_climatology_fields(self):
        s = get_schema("gold", "grid_daily_line_slap_support")
        names = [f.name for f in s.fields]
        assert "line_slap_anomaly" in names
        assert "line_slap_percentile" in names

    def test_final_index(self):
        s = get_schema("gold", "grid_daily_line_slap_support")
        names = [f.name for f in s.fields]
        assert "line_slap_support_index" in names

    def test_metadata(self):
        s = get_schema("gold", "grid_daily_line_slap_support")
        names = [f.name for f in s.fields]
        for field in ("source_forcing", "quality_flag", "model_version",
                       "config_version", "run_id", "processing_timestamp",
                       "forecast_issue_time", "forecast_valid_time",
                       "forecast_horizon_hours"):
            assert field in names
