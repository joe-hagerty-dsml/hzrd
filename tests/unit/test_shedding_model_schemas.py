"""Tests for the snow shedding model gold output schema."""

from __future__ import annotations

import hazard_platform.features.snow_shedding.schemas  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestSheddingModelSchema:
    def test_registered(self):
        assert "gold.grid_daily_snow_shedding_support" in list_schemas("gold")

    def test_spatial_fields(self):
        s = get_schema("gold", "grid_daily_snow_shedding_support")
        names = [f.name for f in s.fields]
        for field in ("h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
                       "centroid_lat", "centroid_lon"):
            assert field in names

    def test_core_support_fields(self):
        s = get_schema("gold", "grid_daily_snow_shedding_support")
        names = [f.name for f in s.fields]
        for field in ("antecedent_radial_snow", "antecedent_snow_load",
                       "temperature_trigger", "radiation_trigger",
                       "wind_trigger", "load_instability", "retention_loss",
                       "shedding_baseline", "shedding_probability",
                       "shedding_intensity"):
            assert field in names, f"missing {field}"

    def test_temporal_feature_fields(self):
        s = get_schema("gold", "grid_daily_snow_shedding_support")
        names = [f.name for f in s.fields]
        for field in ("cumulative_shedding_opportunity_3d",
                       "cumulative_shedding_opportunity_7d",
                       "cumulative_shedding_opportunity_30d",
                       "chronic_shedding_functional",
                       "shedding_exceedance_count_7d"):
            assert field in names

    def test_climatology_fields(self):
        s = get_schema("gold", "grid_daily_snow_shedding_support")
        names = [f.name for f in s.fields]
        assert "shedding_anomaly" in names
        assert "shedding_percentile" in names

    def test_final_index(self):
        s = get_schema("gold", "grid_daily_snow_shedding_support")
        names = [f.name for f in s.fields]
        assert "snow_shedding_support_index" in names

    def test_metadata(self):
        s = get_schema("gold", "grid_daily_snow_shedding_support")
        names = [f.name for f in s.fields]
        for field in ("source_forcing", "quality_flag", "model_version",
                       "config_version", "run_id", "processing_timestamp",
                       "forecast_issue_time", "forecast_valid_time",
                       "forecast_horizon_hours"):
            assert field in names
