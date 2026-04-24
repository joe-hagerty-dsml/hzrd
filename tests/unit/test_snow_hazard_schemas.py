"""Tests for snow hazard output schema."""
from __future__ import annotations

import hazard_platform.hazards.snow.schemas  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestSnowHazardSchema:
    def test_registered(self):
        assert "gold.grid_daily_snow" in list_schemas("gold")

    def test_spatial_fields(self):
        s = get_schema("gold", "grid_daily_snow")
        names = [f.name for f in s.fields]
        assert "h3_index_res9" in names
        assert "grid_cell_id" in names

    def test_snow_fields(self):
        s = get_schema("gold", "grid_daily_snow")
        names = [f.name for f in s.fields]
        for field in ["wet_snow_temp_band", "wet_snow_precipitation",
                      "sticking_efficiency", "snow_baseline",
                      "snow_hazard_index", "chronic_snow_functional"]:
            assert field in names, f"{field} missing"

    def test_metadata(self):
        s = get_schema("gold", "grid_daily_snow")
        names = [f.name for f in s.fields]
        assert "model_version" in names and "run_id" in names
