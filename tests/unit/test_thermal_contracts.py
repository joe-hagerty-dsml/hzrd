"""Tests for thermal support schema contracts."""

from __future__ import annotations

import pytest

import hazard_platform.features.thermal_support.thermal_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestThermalSchemaRegistration:
    def test_temperature_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.min_temperature" in schemas
        assert "silver.max_temperature" in schemas
        assert "silver.mean_temperature" in schemas

    def test_radiation_humidity_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.thermal_radiation" in schemas
        assert "silver.thermal_humidity_support" in schemas
        assert "silver.thermal_min_humidity" in schemas
        assert "silver.thermal_max_humidity" in schemas
        assert "silver.thermal_vpd" in schemas

    def test_derived_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.diurnal_temperature_range" in schemas
        assert "silver.hot_day_threshold" in schemas
        assert "silver.freeze_threshold" in schemas
        assert "silver.thermal_cycle" in schemas
        assert "silver.heating_degree" in schemas
        assert "silver.cooling_degree" in schemas
        assert "silver.solar_thermal_loading" in schemas
        assert "silver.thermal_favorability_baseline" in schemas

    def test_climatology_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.temperature_climatology" in schemas
        assert "silver.temperature_percentiles" in schemas
        assert "silver.heat_threshold_baseline" in schemas
        assert "silver.cold_threshold_baseline" in schemas
        assert "silver.thermal_cycle_climatology" in schemas

    def test_forecast_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.forecast_thermal_temperature" in schemas
        assert "silver.forecast_thermal_radiation" in schemas
        assert "silver.forecast_thermal_humidity" in schemas
        assert "silver.forecast_thermal_vpd" in schemas

    def test_qa_schemas(self):
        schemas = list_schemas("gold")
        assert "gold.thermal_support_quality_summary" in schemas
        assert "gold.temperature_support_quality_summary" in schemas
        assert "gold.radiation_support_quality_summary" in schemas

    def test_min_temp_schema_fields(self):
        schema = get_schema("silver", "min_temperature")
        field_names = [f.name for f in schema.fields]
        assert "h3_index_res9" in field_names
        assert "grid_cell_id" in field_names
        assert "date" in field_names
        assert "temperature_min_c" in field_names

    def test_hot_day_schema_fields(self):
        schema = get_schema("silver", "hot_day_threshold")
        field_names = [f.name for f in schema.fields]
        assert "is_hot_day" in field_names
        assert "is_extreme_hot_day" in field_names
