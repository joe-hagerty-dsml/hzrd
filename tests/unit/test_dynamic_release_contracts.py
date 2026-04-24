"""Tests for dynamic-release / line-slap schema contracts (Section 5G)."""

from __future__ import annotations

import hazard_platform.features.dynamic_release_support.dynamic_release_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestDynamicReleaseContracts:
    def test_wind_directional_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_wind_direction_variability_support",
            "ri_wind_excitation_support",
            "ri_crosswind_support_proxy",
        ):
            assert f"silver.{name}" in s, f"missing silver.{name}"

    def test_temperature_schemas(self):
        s = list_schemas("silver")
        assert "silver.ri_dynamic_release_temperature_support" in s

    def test_derived_dynamic_release_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_recent_release_support",
            "ri_release_transition_support",
            "ri_asymmetric_loading_support",
            "ri_dynamic_excitation_support",
            "ri_rebound_opportunity_support",
            "ri_line_slap_favorability_baseline_support",
        ):
            assert f"silver.{name}" in s

    def test_temporal_baseline_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_dynamic_release_climatology",
            "ri_dynamic_release_percentiles",
            "ri_line_slap_threshold_support",
            "ri_release_transition_baseline_support",
        ):
            assert f"silver.{name}" in s

    def test_qa_schemas(self):
        g = list_schemas("gold")
        for name in (
            "dynamic_release_support_quality_summary",
            "line_slap_support_quality_summary",
            "release_transition_support_quality_summary",
        ):
            assert f"gold.{name}" in g

    def test_reuses_5e_forecast_schemas(self):
        """5G does NOT re-register the forecast tables — they belong to 5E."""
        s = list_schemas("silver")
        for name in ("forecast_ri_temperature", "forecast_ri_radiation",
                      "forecast_ri_humidity", "forecast_ri_wind"):
            assert f"silver.{name}" in s

    def test_baseline_fields(self):
        sch = get_schema("silver", "ri_line_slap_favorability_baseline_support")
        names = [f.name for f in sch.fields]
        assert "line_slap_favorability_baseline" in names
        assert "h3_index_res9" in names and "grid_cell_id" in names
