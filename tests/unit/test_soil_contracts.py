"""Tests for soil saturation precursor schema registration."""

from __future__ import annotations

import pytest

import hazard_platform.features.soil_support.soil_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestSoilContracts:
    def test_meteorological_schemas_registered(self):
        schemas = list_schemas("silver")
        for name in ["precipitation", "temperature", "vpd", "radiation", "humidity"]:
            assert f"silver.{name}" in schemas, f"Missing: silver.{name}"

    def test_soil_property_schemas_registered(self):
        schemas = list_schemas("silver")
        for name in [
            "soil_hydrologic_group", "soil_drainage_class", "soil_permeability",
            "soil_awc", "soil_texture", "soil_restrictive_depth", "soil_wetness",
        ]:
            assert f"silver.{name}" in schemas, f"Missing: silver.{name}"

    def test_terrain_hydro_schemas_registered(self):
        schemas = list_schemas("silver")
        for name in ["flow_accumulation", "topographic_wetness_index", "relief_position"]:
            assert f"silver.{name}" in schemas, f"Missing: silver.{name}"

    def test_derived_schemas_registered(self):
        schemas = list_schemas("silver")
        for name in [
            "runoff_coefficient", "infiltration_capacity", "drainage_factor",
            "storage_capacity", "surface_wetness", "lateral_redistribution",
        ]:
            assert f"silver.{name}" in schemas, f"Missing: silver.{name}"

    def test_climatology_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.precipitation_climatology" in schemas
        assert "silver.wetness_baseline" in schemas
        assert "silver.saturation_threshold" in schemas

    def test_forecast_schemas_registered(self):
        schemas = list_schemas("silver")
        for name in [
            "forecast_precipitation", "forecast_temperature",
            "forecast_vpd", "forecast_radiation",
        ]:
            assert f"silver.{name}" in schemas, f"Missing: silver.{name}"

    def test_precip_schema_has_required_fields(self):
        schema = get_schema("silver", "precipitation")
        names = [f.name for f in schema.fields]
        assert "h3_index_res9" in names
        assert "date" in names
        assert "precipitation_mm" in names
        assert "_is_mock" in names

    def test_forecast_precip_has_horizon(self):
        schema = get_schema("silver", "forecast_precipitation")
        names = [f.name for f in schema.fields]
        assert "forecast_issue_time" in names
        assert "forecast_valid_time" in names
        assert "forecast_horizon_hours" in names
