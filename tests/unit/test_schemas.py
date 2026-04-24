"""Tests for schema registry."""

from __future__ import annotations

import pytest

import hazard_platform.schemas.bronze  # noqa: F401
import hazard_platform.schemas.gold  # noqa: F401
import hazard_platform.schemas.silver  # noqa: F401
from hazard_platform.schemas._registry import get_all_schemas, get_schema, list_schemas


class TestSchemaRegistry:
    def test_bronze_schemas_registered(self):
        schemas = list_schemas("bronze")
        assert "bronze.terrain" in schemas
        assert "bronze.soils" in schemas
        assert "bronze.landcover" in schemas
        assert "bronze.coast" in schemas
        assert "bronze.marine" in schemas

    def test_silver_schemas_registered(self):
        schemas = list_schemas("silver")
        assert len(schemas) >= 11

    def test_gold_schemas_registered(self):
        schemas = list_schemas("gold")
        assert "gold.source_support" in schemas

    def test_get_schema(self):
        schema = get_schema("bronze", "terrain")
        field_names = [f.name for f in schema.fields]
        assert "elevation_m" in field_names
        assert "_source_id" in field_names

    def test_get_missing_schema(self):
        with pytest.raises(KeyError):
            get_schema("bronze", "nonexistent")

    def test_all_schemas(self):
        all_schemas = get_all_schemas()
        assert len(all_schemas) >= 19
