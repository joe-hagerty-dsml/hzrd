"""Tests for derived hydrologic support computations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.soil_support.config import SoilClippingConfig, SoilMappingsConfig
from hazard_platform.features.soil_support.hydrologic_support_builder import (
    compute_drainage_factor,
    compute_infiltration_capacity,
    compute_lateral_redistribution,
    compute_runoff_coefficient,
    compute_saturation_thresholds,
    compute_storage_capacity,
    compute_surface_wetness_index,
    compute_twi,
)


@pytest.fixture
def mappings():
    return SoilMappingsConfig()


@pytest.fixture
def clipping():
    return SoilClippingConfig()


class TestInfiltrationCapacity:
    def test_positive_values(self, mappings, clipping):
        hsg = pd.Series(["A", "B", "C", "D"])
        texture = pd.Series(["sand", "loam", "clay_loam", "clay"])
        drainage = pd.Series(["well_drained", "moderately_well", "poorly", "very_poorly"])
        result = compute_infiltration_capacity(hsg, texture, drainage, mappings, clipping)
        assert (result >= 0).all()

    def test_group_a_higher_than_d(self, mappings, clipping):
        hsg_a = pd.Series(["A"])
        hsg_d = pd.Series(["D"])
        tex = pd.Series(["loam"])
        drain = pd.Series(["well_drained"])
        r_a = compute_infiltration_capacity(hsg_a, tex, drain, mappings, clipping)
        r_d = compute_infiltration_capacity(hsg_d, tex, drain, mappings, clipping)
        assert r_a.iloc[0] > r_d.iloc[0]


class TestStorageCapacity:
    def test_positive(self, mappings, clipping):
        awc = pd.Series([0.15, 0.10])
        depth = pd.Series([100.0, 100.0])
        rdepth = pd.Series([150.0, 50.0])
        tex = pd.Series(["loam", "clay"])
        result = compute_storage_capacity(awc, depth, rdepth, tex, mappings, clipping)
        assert (result >= 0).all()

    def test_restrictive_depth_limits_storage(self, mappings, clipping):
        awc = pd.Series([0.15, 0.15])
        depth = pd.Series([200.0, 200.0])
        rdepth = pd.Series([50.0, 200.0])
        tex = pd.Series(["loam", "loam"])
        result = compute_storage_capacity(awc, depth, rdepth, tex, mappings, clipping)
        assert result.iloc[0] < result.iloc[1]  # shallow restrictive → less storage


class TestRunoffCoefficient:
    def test_bounded_zero_one(self, mappings, clipping):
        hsg = pd.Series(["A", "B", "C", "D"])
        slope = pd.Series([0.01, 0.05, 0.1, 0.2])
        drain = pd.Series(["well_drained"] * 4)
        result = compute_runoff_coefficient(hsg, slope, drain, mappings, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_steeper_slope_more_runoff(self, mappings, clipping):
        hsg = pd.Series(["B", "B"])
        slope = pd.Series([0.01, 0.3])
        drain = pd.Series(["well_drained", "well_drained"])
        result = compute_runoff_coefficient(hsg, slope, drain, mappings, clipping)
        assert result.iloc[1] > result.iloc[0]


class TestDrainageFactor:
    def test_bounded(self, mappings, clipping):
        drain = pd.Series(["well_drained", "poorly"])
        perm = pd.Series([20.0, 2.0])
        rdepth = pd.Series([150.0, 50.0])
        result = compute_drainage_factor(drain, perm, rdepth, mappings, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestTWI:
    def test_valid_range(self, clipping):
        fa = pd.Series([10.0, 100.0, 1000.0])
        slope = pd.Series([0.1, 0.1, 0.01])
        result = compute_twi(fa, slope, clipping)
        assert (result >= 0).all()
        assert (result <= 25).all()

    def test_higher_fa_higher_twi(self, clipping):
        fa = pd.Series([10.0, 1000.0])
        slope = pd.Series([0.1, 0.1])
        result = compute_twi(fa, slope, clipping)
        assert result.iloc[1] > result.iloc[0]


class TestSurfaceWetness:
    def test_bounded(self):
        twi = pd.Series([5.0, 15.0])
        drain = pd.Series([0.8, 0.2])
        storage = pd.Series([200.0, 50.0])
        result = compute_surface_wetness_index(twi, drain, storage)
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestLateralRedistribution:
    def test_bounded(self):
        fa = pd.Series([10.0, 500.0])
        relief = pd.Series([0.8, 0.2])
        slope = pd.Series([0.1, 0.1])
        result = compute_lateral_redistribution(fa, relief, slope)
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestSaturationThresholds:
    def test_ordering(self):
        storage = pd.Series([100.0, 200.0, 300.0])
        result = compute_saturation_thresholds(storage)
        for i in range(len(storage)):
            assert result["wilting_point_mm"].iloc[i] < result["field_capacity_mm"].iloc[i]
            assert result["field_capacity_mm"].iloc[i] < result["saturation_threshold_mm"].iloc[i]
