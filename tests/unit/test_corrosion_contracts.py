"""Tests for corrosion support schema contracts."""

from __future__ import annotations

import pytest

import hazard_platform.features.corrosion_support.corrosion_contracts  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestCorrosionSchemaRegistration:
    """Verify all corrosion support schemas are properly registered."""

    def test_chemistry_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.chloride_dry_deposition" in schemas
        assert "silver.chloride_wet_deposition" in schemas
        assert "silver.chloride_total_deposition" in schemas
        assert "silver.chloride_concentration" in schemas
        assert "silver.sulfur_dioxide_dry_deposition" in schemas
        assert "silver.sulfur_nitrogen_wet_deposition" in schemas

    def test_humidity_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.humidity_support" in schemas
        assert "silver.min_humidity" in schemas
        assert "silver.max_humidity" in schemas
        assert "silver.specific_humidity" in schemas

    def test_met_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.corrosion_precipitation" in schemas
        assert "silver.corrosion_temperature" in schemas
        assert "silver.corrosion_radiation" in schemas

    def test_coastal_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.distance_to_coast" in schemas
        assert "silver.marine_exposure_support" in schemas
        assert "silver.salt_spray_support" in schemas
        assert "silver.open_water_adjacency" in schemas

    def test_derived_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.time_of_wetness_support" in schemas
        assert "silver.wet_dry_cycle_support" in schemas
        assert "silver.chloride_loading_index" in schemas
        assert "silver.sulfur_loading_index" in schemas
        assert "silver.marine_chloride_support" in schemas
        assert "silver.corrosion_potential_baseline" in schemas

    def test_climatology_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.chloride_climatology" in schemas
        assert "silver.sulfur_climatology" in schemas
        assert "silver.wetness_climatology" in schemas
        assert "silver.corrosion_percentiles" in schemas
        assert "silver.corrosion_threshold_support" in schemas

    def test_forecast_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.forecast_corrosion_precipitation" in schemas
        assert "silver.forecast_corrosion_temperature" in schemas
        assert "silver.forecast_corrosion_humidity" in schemas
        assert "silver.forecast_corrosion_radiation" in schemas

    def test_qa_schemas_registered(self):
        schemas = list_schemas("gold")
        assert "gold.corrosion_support_quality_summary" in schemas
        assert "gold.chemistry_support_quality_summary" in schemas
        assert "gold.wetness_support_quality_summary" in schemas

    def test_chloride_deposition_has_spatial_fields(self):
        schema = get_schema("silver", "chloride_dry_deposition")
        field_names = [f.name for f in schema.fields]
        assert "h3_index_res9" in field_names
        assert "centroid_lat" in field_names
        assert "centroid_lon" in field_names
        assert "date" in field_names
        assert "chloride_dry_mg_m2_day" in field_names
        assert "_is_mock" in field_names

    def test_tow_schema_fields(self):
        schema = get_schema("silver", "time_of_wetness_support")
        field_names = [f.name for f in schema.fields]
        assert "tow_fraction" in field_names
        assert "tow_class" in field_names

    def test_corrosion_baseline_schema_fields(self):
        schema = get_schema("silver", "corrosion_potential_baseline")
        field_names = [f.name for f in schema.fields]
        assert "corrosion_baseline_index" in field_names
        assert "corrosivity_category" in field_names

    def test_forecast_schema_has_forecast_fields(self):
        schema = get_schema("silver", "forecast_corrosion_precipitation")
        field_names = [f.name for f in schema.fields]
        assert "forecast_issue_time" in field_names
        assert "forecast_valid_time" in field_names
        assert "forecast_horizon_hours" in field_names
        assert "forecast_precipitation_mm" in field_names
