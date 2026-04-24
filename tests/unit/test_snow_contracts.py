"""Tests for snow support schema contracts."""

from __future__ import annotations

import pytest
import hazard_platform.features.snow_support.snow_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestSnowSchemaRegistration:
    def test_source_schemas(self):
        s = list_schemas("silver")
        for name in ("snow_min_temperature", "snow_max_temperature", "snow_mean_temperature",
                      "snow_precipitation", "snow_humidity_support", "snow_specific_humidity",
                      "snow_wind_speed", "snow_wind_direction", "snow_radiation"):
            assert f"silver.{name}" in s, f"Missing: silver.{name}"

    def test_derived_schemas(self):
        s = list_schemas("silver")
        for name in ("wet_snow_temperature_support", "snow_precip_phase_support",
                      "wet_snow_precip_support", "snow_sticking_efficiency_support",
                      "snow_wetness_retention_support", "radial_snow_baseline_support",
                      "snow_density_support"):
            assert f"silver.{name}" in s, f"Missing: silver.{name}"

    def test_climatology_schemas(self):
        s = list_schemas("silver")
        assert "silver.snow_climatology" in s
        assert "silver.snow_percentiles" in s
        assert "silver.snow_threshold_support" in s

    def test_forecast_schemas(self):
        s = list_schemas("silver")
        for name in ("forecast_snow_temperature", "forecast_snow_precipitation",
                      "forecast_snow_humidity", "forecast_snow_wind", "forecast_snow_radiation"):
            assert f"silver.{name}" in s

    def test_qa_schema(self):
        assert "gold.snow_support_quality_summary" in list_schemas("gold")

    def test_wet_snow_temp_fields(self):
        sch = get_schema("silver", "wet_snow_temperature_support")
        names = [f.name for f in sch.fields]
        assert "h3_index_res9" in names and "grid_cell_id" in names
        assert "wet_snow_temp_band" in names
