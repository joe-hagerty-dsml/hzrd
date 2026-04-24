"""Tests for wetness support builder computations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.corrosion_support.config import (
    ChemistryMappingsConfig,
    CorrosionClippingConfig,
    WetnessThresholdConfig,
)
from hazard_platform.features.corrosion_support.wet_dry_cycle_builder import (
    compute_wet_dry_cycles,
)
from hazard_platform.features.corrosion_support.wetness_support_builder import (
    classify_tow,
    compute_time_of_wetness,
    compute_wet_state,
)


@pytest.fixture
def wetness_cfg():
    return WetnessThresholdConfig()


@pytest.fixture
def clipping():
    return CorrosionClippingConfig()


@pytest.fixture
def mappings():
    return ChemistryMappingsConfig()


class TestTimeOfWetness:
    def test_bounded_zero_one(self, wetness_cfg, clipping):
        hum_mean = pd.Series([40.0, 60.0, 80.0, 95.0])
        hum_max = pd.Series([50.0, 75.0, 90.0, 100.0])
        precip = pd.Series([0.0, 0.0, 5.0, 20.0])
        temp = pd.Series([15.0, 15.0, 15.0, 15.0])
        result = compute_time_of_wetness(
            hum_mean, hum_max, precip, temp, wetness_cfg, clipping,
        )
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_high_humidity_higher_tow(self, wetness_cfg, clipping):
        hum_mean_low = pd.Series([40.0])
        hum_mean_high = pd.Series([95.0])
        hum_max = pd.Series([100.0])
        precip = pd.Series([0.0])
        temp = pd.Series([20.0])
        r_low = compute_time_of_wetness(
            hum_mean_low, hum_max, precip, temp, wetness_cfg, clipping,
        )
        r_high = compute_time_of_wetness(
            hum_mean_high, hum_max, precip, temp, wetness_cfg, clipping,
        )
        assert r_high.iloc[0] > r_low.iloc[0]

    def test_freezing_penalty(self, wetness_cfg, clipping):
        hum = pd.Series([90.0])
        hum_max = pd.Series([95.0])
        precip = pd.Series([5.0])
        temp_warm = pd.Series([20.0])
        temp_cold = pd.Series([-5.0])
        r_warm = compute_time_of_wetness(
            hum, hum_max, precip, temp_warm, wetness_cfg, clipping,
        )
        r_cold = compute_time_of_wetness(
            hum, hum_max, precip, temp_cold, wetness_cfg, clipping,
        )
        assert r_cold.iloc[0] < r_warm.iloc[0]


class TestWetState:
    def test_wet_conditions(self, wetness_cfg):
        hum = pd.Series([90.0, 50.0, 70.0, 85.0])
        precip = pd.Series([0.0, 5.0, 0.0, 0.0])
        result = compute_wet_state(hum, precip, wetness_cfg)
        assert result.iloc[0] is True or result.iloc[0] == True  # high humidity
        assert result.iloc[1] is True or result.iloc[1] == True  # precipitation
        assert result.iloc[2] is False or result.iloc[2] == False  # dry
        assert result.iloc[3] is True or result.iloc[3] == True  # above threshold


class TestTOWClassification:
    def test_classes(self, mappings):
        tow = pd.Series([0.05, 0.15, 0.35, 0.6, 0.85])
        result = classify_tow(tow, mappings)
        assert result.iloc[0] == "tau1"
        assert result.iloc[1] == "tau2"
        assert result.iloc[2] == "tau3"
        assert result.iloc[3] == "tau4"
        assert result.iloc[4] == "tau5"


class TestWetDryCycles:
    def test_no_transitions(self, clipping):
        wet = pd.Series([True, True, True, True, True])
        h3 = pd.Series(["cell_a"] * 5)
        dates = pd.Series(pd.date_range("2020-01-01", periods=5))
        result = compute_wet_dry_cycles(wet, h3, dates, window_days=5, clipping=clipping)
        assert (result == 0).all()

    def test_transitions_counted(self, clipping):
        wet = pd.Series([True, False, True, False, True])
        h3 = pd.Series(["cell_a"] * 5)
        dates = pd.Series(pd.date_range("2020-01-01", periods=5))
        result = compute_wet_dry_cycles(wet, h3, dates, window_days=5, clipping=clipping)
        # 4 transitions in total: T→F, F→T, T→F, F→T
        assert result.iloc[-1] == 4

    def test_nonneg(self, clipping):
        wet = pd.Series([True, False, True, True, False, True])
        h3 = pd.Series(["cell_a"] * 6)
        dates = pd.Series(pd.date_range("2020-01-01", periods=6))
        result = compute_wet_dry_cycles(wet, h3, dates, window_days=30, clipping=clipping)
        assert (result >= 0).all()

    def test_per_cell_grouping(self, clipping):
        wet = pd.Series([True, False, True, True, True, True])
        h3 = pd.Series(["cell_a", "cell_a", "cell_a", "cell_b", "cell_b", "cell_b"])
        dates = pd.Series(pd.date_range("2020-01-01", periods=3).tolist() * 2)
        result = compute_wet_dry_cycles(wet, h3, dates, window_days=5, clipping=clipping)
        # cell_a has transitions, cell_b has none
        cell_b_cycles = result[h3.values == "cell_b"]
        assert (cell_b_cycles == 0).all()
