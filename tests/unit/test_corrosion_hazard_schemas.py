"""Tests for corrosion hazard output schema."""

from __future__ import annotations

import pytest

import hazard_platform.hazards.corrosion.schemas  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestCorrosionHazardSchema:
    def test_gold_schema_registered(self):
        schemas = list_schemas("gold")
        assert "gold.grid_daily_corrosion" in schemas

    def test_schema_has_spatial_fields(self):
        schema = get_schema("gold", "grid_daily_corrosion")
        field_names = [f.name for f in schema.fields]
        assert "h3_index_res9" in field_names
        assert "centroid_lat" in field_names
        assert "centroid_lon" in field_names

    def test_schema_has_temporal_fields(self):
        schema = get_schema("gold", "grid_daily_corrosion")
        field_names = [f.name for f in schema.fields]
        assert "date" in field_names
        assert "timestamp" in field_names

    def test_schema_has_chemistry_fields(self):
        schema = get_schema("gold", "grid_daily_corrosion")
        field_names = [f.name for f in schema.fields]
        assert "chloride_loading" in field_names
        assert "sulfur_loading" in field_names
        assert "marine_chloride_loading" in field_names
        assert "time_of_wetness" in field_names

    def test_schema_has_hazard_fields(self):
        schema = get_schema("gold", "grid_daily_corrosion")
        field_names = [f.name for f in schema.fields]
        assert "corrosion_hazard_index" in field_names
        assert "corrosion_baseline" in field_names
        assert "chronic_corrosion_functional" in field_names
        assert "corrosion_anomaly" in field_names

    def test_schema_has_metadata(self):
        schema = get_schema("gold", "grid_daily_corrosion")
        field_names = [f.name for f in schema.fields]
        assert "model_version" in field_names
        assert "run_id" in field_names
        assert "processing_timestamp" in field_names
