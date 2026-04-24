"""Tests for ice hazard output schema."""

from __future__ import annotations

import pytest

import hazard_platform.hazards.ice.schemas  # noqa: F401
from hazard_platform.schemas._registry import get_schema, list_schemas


class TestIceHazardSchema:
    def test_registered(self):
        assert "gold.grid_daily_ice" in list_schemas("gold")

    def test_spatial_fields(self):
        s = get_schema("gold", "grid_daily_ice")
        names = [f.name for f in s.fields]
        assert "h3_index_res9" in names
        assert "grid_cell_id" in names

    def test_icing_fields(self):
        s = get_schema("gold", "grid_daily_ice")
        names = [f.name for f in s.fields]
        for f in ("freezing_opportunity", "near_freezing_precipitation",
                   "wetness_retention", "icing_efficiency", "icing_baseline",
                   "ice_hazard_index", "chronic_icing_functional"):
            assert f in names, f"{f} missing"

    def test_metadata(self):
        s = get_schema("gold", "grid_daily_ice")
        names = [f.name for f in s.fields]
        assert "model_version" in names and "run_id" in names
