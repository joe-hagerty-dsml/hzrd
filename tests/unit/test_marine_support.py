"""Tests for marine and coastal exposure support computations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    CorrosionClippingConfig,
    MarineExposureConfig,
)
from hazard_platform.features.corrosion_support.marine_support_builder import (
    classify_corrosivity,
    compute_corrosion_potential_baseline,
    compute_marine_chloride,
    compute_marine_exposure,
    compute_open_water_adjacency,
    compute_salt_spray,
)


@pytest.fixture
def marine_cfg():
    return MarineExposureConfig()


@pytest.fixture
def clipping():
    return CorrosionClippingConfig()


@pytest.fixture
def mappings():
    return ChemistryMappingsConfig()


class TestMarineExposure:
    def test_bounded_zero_one(self, marine_cfg, clipping):
        dist = pd.Series([0.1, 1.0, 5.0, 20.0, 50.0])
        result = compute_marine_exposure(dist, marine_cfg, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_closer_higher_exposure(self, marine_cfg, clipping):
        dist = pd.Series([0.5, 30.0])
        result = compute_marine_exposure(dist, marine_cfg, clipping)
        assert result.iloc[0] > result.iloc[1]

    def test_exponential_decay(self, marine_cfg, clipping):
        dist = pd.Series([0.0, 10.0, 20.0])
        result = compute_marine_exposure(dist, marine_cfg, clipping)
        # Each step should reduce exposure
        assert result.iloc[0] > result.iloc[1] > result.iloc[2]


class TestSaltSpray:
    def test_bounded(self, marine_cfg, clipping):
        dist = pd.Series([0.1, 1.0, 10.0, 50.0])
        result = compute_salt_spray(dist, marine_cfg, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_sharper_decay_than_marine(self, marine_cfg, clipping):
        dist = pd.Series([5.0])
        marine = compute_marine_exposure(dist, marine_cfg, clipping)
        spray = compute_salt_spray(dist, marine_cfg, clipping)
        assert spray.iloc[0] <= marine.iloc[0]


class TestOpenWaterAdjacency:
    def test_bounded(self, marine_cfg):
        dist = pd.Series([0.0, 2.0, 10.0, 50.0])
        result = compute_open_water_adjacency(dist, marine_cfg)
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestMarineChloride:
    def test_amplification(self, marine_cfg, clipping):
        cl_load = pd.Series([10.0, 10.0])
        marine_exp = pd.Series([0.0, 1.0])
        result = compute_marine_chloride(cl_load, marine_exp, marine_cfg, clipping)
        # Coastal cell should have higher marine chloride
        assert result.iloc[1] > result.iloc[0]

    def test_nonneg(self, marine_cfg, clipping):
        cl_load = pd.Series([0.0, 5.0, 50.0])
        marine_exp = pd.Series([0.5, 0.5, 0.5])
        result = compute_marine_chloride(cl_load, marine_exp, marine_cfg, clipping)
        assert (result >= 0).all()


class TestCorrosionPotentialBaseline:
    def test_bounded_zero_one(self, clipping):
        tow = pd.Series([0.1, 0.3, 0.6, 0.9])
        cl = pd.Series([5.0, 20.0, 50.0, 100.0])
        s = pd.Series([2.0, 8.0, 20.0, 40.0])
        temp = pd.Series([5.0, 15.0, 25.0, 30.0])
        result = compute_corrosion_potential_baseline(tow, cl, s, temp, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_higher_inputs_higher_baseline(self, clipping):
        tow = pd.Series([0.1, 0.9])
        cl = pd.Series([5.0, 100.0])
        s = pd.Series([2.0, 40.0])
        temp = pd.Series([5.0, 30.0])
        result = compute_corrosion_potential_baseline(tow, cl, s, temp, clipping)
        assert result.iloc[1] > result.iloc[0]


class TestCorrosivityClassification:
    def test_categories(self, mappings):
        baseline = pd.Series([0.05, 0.15, 0.35, 0.55, 0.75, 0.95])
        result = classify_corrosivity(baseline, mappings.corrosivity_category)
        assert result.iloc[0] == "C1"
        assert result.iloc[1] == "C2"
        assert result.iloc[2] == "C3"
        assert result.iloc[3] == "C4"
        assert result.iloc[4] == "C5"
        assert result.iloc[5] == "CX"
