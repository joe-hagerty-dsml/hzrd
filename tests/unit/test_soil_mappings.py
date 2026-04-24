"""Tests for soil categorical-to-numeric mappings."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.features.soil_support.config import SoilMappingsConfig
from hazard_platform.features.soil_support.soil_mappings import (
    classify_restrictive_depth,
    map_drainage_class_to_coefficient,
    map_hydrologic_group_to_infiltration,
    map_hydrologic_group_to_runoff,
    map_texture_to_infiltration_factor,
    map_texture_to_storage_factor,
    restrictive_depth_drainage_penalty,
)


@pytest.fixture
def mappings():
    return SoilMappingsConfig()


class TestHydrologicGroupMappings:
    def test_runoff_all_groups(self, mappings):
        groups = pd.Series(["A", "B", "C", "D"])
        result = map_hydrologic_group_to_runoff(groups, mappings)
        assert result.iloc[0] == 0.15  # A
        assert result.iloc[3] == 0.70  # D
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_infiltration_decreasing(self, mappings):
        groups = pd.Series(["A", "B", "C", "D"])
        result = map_hydrologic_group_to_infiltration(groups, mappings)
        for i in range(3):
            assert result.iloc[i] > result.iloc[i + 1]

    def test_unknown_group_gets_default(self, mappings):
        groups = pd.Series(["X"])
        result = map_hydrologic_group_to_runoff(groups, mappings)
        assert result.iloc[0] == 0.30  # default = B


class TestDrainageMappings:
    def test_drainage_coefficient_range(self, mappings):
        classes = pd.Series([
            "excessively_drained", "well_drained", "moderately_well",
            "somewhat_poorly", "poorly", "very_poorly",
        ])
        result = map_drainage_class_to_coefficient(classes, mappings)
        assert (result >= 0).all()
        assert (result <= 1).all()
        # Better drained = higher coefficient
        assert result.iloc[0] > result.iloc[-1]


class TestTextureMappings:
    def test_infiltration_factor_sand_highest(self, mappings):
        textures = pd.Series(["sand", "loam", "clay"])
        result = map_texture_to_infiltration_factor(textures, mappings)
        assert result.iloc[0] > result.iloc[1] > result.iloc[2]

    def test_storage_factor_bounded(self, mappings):
        textures = pd.Series(list(mappings.texture_storage_factor.keys()))
        result = map_texture_to_storage_factor(textures, mappings)
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestRestrictiveDepth:
    def test_classification(self):
        depths = pd.Series([30.0, 75.0, 150.0])
        result = classify_restrictive_depth(depths)
        assert result.iloc[0] == "shallow"
        assert result.iloc[1] == "moderate"
        assert result.iloc[2] == "deep"

    def test_drainage_penalty(self):
        depths = pd.Series([30.0, 75.0, 200.0])
        penalty = restrictive_depth_drainage_penalty(depths)
        assert penalty.iloc[0] == 0.7   # shallow
        assert penalty.iloc[1] == 0.85  # moderate
        assert penalty.iloc[2] == 1.0   # deep
