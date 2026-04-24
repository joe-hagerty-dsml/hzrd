"""Tests for the complete soil support pipeline."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from hazard_platform.features.soil_support.config import SoilMappingsConfig, SoilSupportConfig
from hazard_platform.features.soil_support.soil_support_builder import SoilSupportPipeline
from hazard_platform.features.soil_support.soil_validation import run_soil_property_validation


class TestSoilSupportPipeline:
    @pytest.fixture
    def pipeline(self, small_domain_config):
        return SoilSupportPipeline(
            domain_config=small_domain_config,
            support_config=SoilSupportConfig(),
            mappings_config=SoilMappingsConfig(),
        )

    @pytest.fixture
    def tables(self, pipeline, sample_grid):
        return pipeline.run(
            sample_grid,
            start_date=datetime.date(2023, 1, 1),
            end_date=datetime.date(2023, 1, 10),
        )

    def test_all_required_tables_present(self, tables):
        required = [
            "precipitation", "temperature", "vpd", "radiation", "humidity",
            "soil_hydrologic_group", "soil_drainage_class", "soil_permeability",
            "soil_awc", "soil_texture", "soil_restrictive_depth", "soil_wetness",
            "flow_accumulation", "twi", "relief_position",
            "infiltration_capacity", "storage_capacity", "runoff_coefficient",
            "drainage_factor", "surface_wetness", "lateral_redistribution",
            "saturation_threshold", "precipitation_climatology",
        ]
        for t in required:
            assert t in tables, f"Missing table: {t}"

    def test_meteorological_tables_have_dates(self, tables):
        for name in ["precipitation", "temperature", "vpd", "radiation", "humidity"]:
            assert "date" in tables[name].columns

    def test_soil_tables_match_grid_size(self, tables, sample_grid):
        for name in ["soil_hydrologic_group", "soil_drainage_class", "soil_permeability",
                      "soil_awc", "soil_texture"]:
            assert len(tables[name]) == len(sample_grid)

    def test_derived_tables_match_grid_size(self, tables, sample_grid):
        for name in ["infiltration_capacity", "storage_capacity",
                      "runoff_coefficient", "drainage_factor"]:
            assert len(tables[name]) == len(sample_grid)

    def test_saturation_thresholds_ordering(self, tables):
        t = tables["saturation_threshold"]
        assert (t["wilting_point_mm"] < t["field_capacity_mm"]).all()
        assert (t["field_capacity_mm"] < t["saturation_threshold_mm"]).all()

    def test_climatology_has_monthly(self, tables):
        clim = tables["precipitation_climatology"]
        assert "period_type" in clim.columns
        monthly = clim[clim["period_type"] == "monthly"]
        assert len(monthly) > 0

    def test_all_tables_pass_validation(self, tables):
        reports = run_soil_property_validation(tables)
        for r in reports:
            assert r.passed, f"Validation failed for {r.table_name}: {r.summary}"
