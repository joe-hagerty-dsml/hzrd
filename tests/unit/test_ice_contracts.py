"""Tests for ice support schema contracts."""

from __future__ import annotations

import pytest

import hazard_platform.features.ice_support.ice_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestIceSchemaRegistration:
    def test_temperature_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.ice_min_temperature" in schemas
        assert "silver.ice_max_temperature" in schemas
        assert "silver.ice_mean_temperature" in schemas

    def test_precip_humidity_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.ice_precipitation" in schemas
        assert "silver.ice_humidity_support" in schemas
        assert "silver.ice_min_humidity" in schemas
        assert "silver.ice_max_humidity" in schemas
        assert "silver.ice_specific_humidity" in schemas

    def test_wind_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.ice_wind_speed" in schemas
        assert "silver.ice_wind_direction" in schemas
        assert "silver.ice_gust_factor" in schemas

    def test_derived_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.freezing_opportunity" in schemas
        assert "silver.near_freezing_precipitation" in schemas
        assert "silver.wetness_retention" in schemas
        assert "silver.icing_efficiency" in schemas
        assert "silver.precip_liquid_equivalent" in schemas
        assert "silver.icing_favorability_baseline" in schemas

    def test_climatology_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.icing_climatology" in schemas
        assert "silver.icing_percentiles" in schemas
        assert "silver.freezing_baseline" in schemas
        assert "silver.precipitation_phase_threshold" in schemas
        assert "silver.icing_threshold" in schemas

    def test_forecast_schemas(self):
        schemas = list_schemas("silver")
        assert "silver.forecast_ice_temperature" in schemas
        assert "silver.forecast_ice_precipitation" in schemas
        assert "silver.forecast_ice_humidity" in schemas
        assert "silver.forecast_ice_wind" in schemas

    def test_qa_schemas(self):
        schemas = list_schemas("gold")
        assert "gold.icing_support_quality_summary" in schemas

    def test_freezing_opportunity_fields(self):
        schema = get_schema("silver", "freezing_opportunity")
        names = [f.name for f in schema.fields]
        assert "h3_index_res9" in names
        assert "grid_cell_id" in names
        assert "freezing_opportunity" in names
        assert "near_freezing_flag" in names

    def test_precip_liquid_fields(self):
        schema = get_schema("silver", "precip_liquid_equivalent")
        names = [f.name for f in schema.fields]
        assert "liquid_equivalent_mm" in names
        assert "rain_fraction" in names
        assert "freezing_rain_fraction" in names
