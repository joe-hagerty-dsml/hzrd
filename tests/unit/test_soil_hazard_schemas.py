"""Tests for soil saturation hazard model schemas."""

from __future__ import annotations

import pytest

from hazard_platform.schemas._registry import get_schema, list_schemas


class TestSoilHazardSchemas:
    def test_gold_soil_saturation_registered(self):
        # Force schema registration by importing the module
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        assert schema is not None

    def test_schema_has_spatial_keys(self):
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        field_names = [f.name for f in schema.fields]
        for key in ["h3_index_res9", "h3_res7", "h3_res8", "centroid_lat", "centroid_lon"]:
            assert key in field_names, f"Missing spatial key: {key}"

    def test_schema_has_temporal_keys(self):
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        field_names = [f.name for f in schema.fields]
        assert "date" in field_names
        assert "timestamp" in field_names

    def test_schema_has_water_balance_fields(self):
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        field_names = [f.name for f in schema.fields]
        for field in [
            "soil_moisture_mm", "saturation_ratio", "drainage_mm",
            "effective_precipitation_mm", "et_mm",
        ]:
            assert field in field_names, f"Missing water balance field: {field}"

    def test_schema_has_hazard_index(self):
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        field_names = [f.name for f in schema.fields]
        assert "hazard_index" in field_names

    def test_schema_has_metadata(self):
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        field_names = [f.name for f in schema.fields]
        for field in ["model_version", "run_id", "processing_timestamp"]:
            assert field in field_names, f"Missing metadata field: {field}"

    def test_schema_field_count(self):
        import hazard_platform.hazards.soil.schemas  # noqa: F401
        schema = get_schema("gold", "grid_daily_soil_saturation")
        # Should have all the fields defined in schemas.py
        assert len(schema.fields) >= 35
