"""Tests for shedding support schema contracts."""

from __future__ import annotations

import hazard_platform.features.snow_shedding_support.shedding_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestSheddingContracts:
    def test_antecedent_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_radial_snow_baseline_support",
            "ri_snow_density_support",
            "ri_antecedent_snow_load_support",
        ):
            assert f"silver.{name}" in s, f"missing silver.{name}"

    def test_temperature_transition_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_min_temperature_harmonized",
            "ri_max_temperature_harmonized",
            "ri_mean_temperature_harmonized",
            "ri_temperature_transition_support",
            "ri_above_freezing_transition_support",
            "ri_freezing_exit_support",
        ):
            assert f"silver.{name}" in s

    def test_radiation_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_radiation_harmonized",
            "ri_surface_warming_support",
            "ri_solar_release_support",
        ):
            assert f"silver.{name}" in s

    def test_wind_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_wind_speed_harmonized",
            "ri_wind_direction_harmonized",
            "ri_gust_factor_support",
            "ri_shedding_wind_support",
        ):
            assert f"silver.{name}" in s

    def test_humidity_schemas(self):
        s = list_schemas("silver")
        assert "silver.ri_humidity_support" in s
        assert "silver.ri_snow_wetness_retention_support" in s

    def test_trigger_schemas(self):
        s = list_schemas("silver")
        for name in (
            "ri_shedding_temperature_trigger_support",
            "ri_shedding_radiation_trigger_support",
            "ri_shedding_wind_trigger_support",
            "ri_load_instability_support",
            "ri_retention_loss_support",
            "ri_shedding_favorability_baseline_support",
        ):
            assert f"silver.{name}" in s

    def test_baseline_tables(self):
        s = list_schemas("silver")
        for name in (
            "ri_shedding_climatology",
            "ri_shedding_percentiles",
            "ri_shedding_threshold_support",
            "ri_transition_event_baseline_support",
        ):
            assert f"silver.{name}" in s

    def test_forecast_schemas(self):
        s = list_schemas("silver")
        for name in (
            "forecast_ri_temperature",
            "forecast_ri_radiation",
            "forecast_ri_humidity",
            "forecast_ri_wind",
        ):
            assert f"silver.{name}" in s

    def test_qa_schemas(self):
        g = list_schemas("gold")
        assert "gold.shedding_support_quality_summary" in g
        assert "gold.transition_support_quality_summary" in g
        assert "gold.snow_release_support_quality_summary" in g

    def test_transition_fields(self):
        sch = get_schema("silver", "ri_temperature_transition_support")
        names = [f.name for f in sch.fields]
        for field in ("h3_index_res9", "grid_cell_id", "date",
                      "delta_t_mean_c", "warming_rate_c_per_day",
                      "rapid_warming_flag", "transition_magnitude"):
            assert field in names, f"missing {field}"

    def test_baseline_fields(self):
        sch = get_schema("silver", "ri_shedding_favorability_baseline_support")
        names = [f.name for f in sch.fields]
        assert "shedding_favorability_baseline" in names

    def test_forecast_fields(self):
        sch = get_schema("silver", "forecast_ri_temperature")
        names = [f.name for f in sch.fields]
        for field in ("forecast_issue_time", "forecast_valid_time",
                      "forecast_horizon_hours",
                      "forecast_temperature_mean_c"):
            assert field in names
