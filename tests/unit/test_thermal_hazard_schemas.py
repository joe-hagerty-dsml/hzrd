"""Tests for thermal hazard output schema."""

from __future__ import annotations

import pytest

import hazard_platform.hazards.thermal.schemas  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestThermalHazardSchema:
    def test_gold_schema_registered(self):
        schemas = list_schemas("gold")
        assert "gold.grid_daily_thermal" in schemas

    def test_spatial_fields(self):
        schema = get_schema("gold", "grid_daily_thermal")
        names = [f.name for f in schema.fields]
        assert "h3_index_res9" in names
        assert "grid_cell_id" in names
        assert "centroid_lat" in names

    def test_thermal_fields(self):
        schema = get_schema("gold", "grid_daily_thermal")
        names = [f.name for f in schema.fields]
        assert "min_temperature" in names
        assert "max_temperature" in names
        assert "mean_temperature" in names
        assert "diurnal_temperature_range" in names
        assert "hot_day_indicator" in names
        assert "freeze_indicator" in names
        assert "solar_thermal_loading" in names

    def test_hazard_fields(self):
        schema = get_schema("gold", "grid_daily_thermal")
        names = [f.name for f in schema.fields]
        assert "thermal_hazard_index" in names
        assert "thermal_baseline" in names
        assert "chronic_thermal_functional" in names
        assert "temperature_anomaly" in names

    def test_metadata(self):
        schema = get_schema("gold", "grid_daily_thermal")
        names = [f.name for f in schema.fields]
        assert "model_version" in names
        assert "run_id" in names
        assert "processing_timestamp" in names
