"""Tests for wind-related schema registration."""

from __future__ import annotations

import pytest

import hazard_platform.schemas.bronze  # noqa: F401
import hazard_platform.schemas.gold  # noqa: F401
import hazard_platform.schemas.silver  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestWindSchemas:
    def test_bronze_wind_registered(self):
        schemas = list_schemas("bronze")
        assert "bronze.wind" in schemas

    def test_silver_wind_schemas_registered(self):
        schemas = list_schemas("silver")
        assert "silver.wind" in schemas
        assert "silver.roughness" in schemas
        assert "silver.coastal_exposure" in schemas
        assert "silver.gust_factor" in schemas
        assert "silver.wind_climatology" in schemas
        assert "silver.wind_forecast" in schemas

    def test_gold_wind_schemas_registered(self):
        schemas = list_schemas("gold")
        assert "gold.wind_source_support" in schemas
        assert "gold.source_quality_summary" in schemas

    def test_wind_schema_has_speed_field(self):
        schema = get_schema("bronze", "wind")
        field_names = [f.name for f in schema.fields]
        assert "wind_speed_mps" in field_names
        assert "wind_direction_deg" in field_names
        assert "gust_speed_mps" in field_names

    def test_silver_wind_has_h3_keys(self):
        schema = get_schema("silver", "wind")
        field_names = [f.name for f in schema.fields]
        assert "h3_index_res9" in field_names
        assert "timestamp" in field_names

    def test_gold_wind_support_has_all_features(self):
        schema = get_schema("gold", "wind_source_support")
        field_names = [f.name for f in schema.fields]
        assert "elevation_m" in field_names
        assert "z0_m" in field_names
        assert "gust_factor" in field_names
        assert "marine_exposure" in field_names
        assert "p99_speed_mps" in field_names
