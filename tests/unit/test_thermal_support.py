"""Tests for thermal support derived builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.thermal_support.config import (
    ThermalClippingConfig,
    ThermalCycleConfig,
    ThermalThresholdsConfig,
)
from hazard_platform.features.thermal_support.degree_day_builder import (
    compute_cooling_degree_days,
    compute_heating_degree_days,
)
from hazard_platform.features.thermal_support.temperature_support_builder import (
    derive_mean_temperature,
    validate_tmin_tmax,
)
from hazard_platform.features.thermal_support.thermal_baseline_builder import (
    compute_solar_thermal_loading,
    compute_thermal_favorability_baseline,
)
from hazard_platform.features.thermal_support.thermal_cycle_builder import (
    compute_diurnal_range,
    compute_freeze_flags,
    compute_freeze_thaw_cycle,
    compute_hot_day_flags,
)


@pytest.fixture
def thresholds():
    return ThermalThresholdsConfig()

@pytest.fixture
def clipping():
    return ThermalClippingConfig()

@pytest.fixture
def cycle_cfg():
    return ThermalCycleConfig()


class TestMeanTemperature:
    def test_formula(self):
        t_min = pd.Series([0.0, 10.0, -5.0])
        t_max = pd.Series([10.0, 20.0, 5.0])
        result = derive_mean_temperature(t_min, t_max)
        np.testing.assert_allclose(result, [5.0, 15.0, 0.0])

    def test_validate_swaps(self, clipping):
        t_min = pd.Series([20.0, 5.0])  # first is wrong (min > max)
        t_max = pd.Series([10.0, 15.0])
        t_min_c, t_max_c = validate_tmin_tmax(t_min, t_max, clipping)
        assert t_min_c.iloc[0] <= t_max_c.iloc[0]


class TestDiurnalRange:
    def test_nonneg(self, cycle_cfg):
        t_min = pd.Series([5.0, 10.0])
        t_max = pd.Series([15.0, 25.0])
        result = compute_diurnal_range(t_min, t_max, cycle_cfg)
        assert (result >= 0).all()

    def test_formula(self):
        t_min = pd.Series([5.0])
        t_max = pd.Series([20.0])
        result = compute_diurnal_range(t_min, t_max)
        assert result.iloc[0] == 15.0


class TestHotDayFlags:
    def test_hot_day(self, thresholds):
        t_max = pd.Series([25.0, 33.0, 40.0])
        result = compute_hot_day_flags(t_max, thresholds)
        assert not result["is_hot_day"].iloc[0]
        assert result["is_hot_day"].iloc[1]
        assert result["is_extreme_hot_day"].iloc[2]

    def test_not_extreme_below_threshold(self, thresholds):
        t_max = pd.Series([35.0])
        result = compute_hot_day_flags(t_max, thresholds)
        assert result["is_hot_day"].iloc[0]
        assert not result["is_extreme_hot_day"].iloc[0]


class TestFreezeFlags:
    def test_freeze_day(self, thresholds):
        t_min = pd.Series([5.0, -1.0, -10.0])
        result = compute_freeze_flags(t_min, thresholds)
        assert not result["is_freeze_day"].iloc[0]
        assert result["is_freeze_day"].iloc[1]
        assert result["is_hard_freeze_day"].iloc[2]


class TestFreezeThawCycle:
    def test_cycle(self, cycle_cfg):
        t_min = pd.Series([-2.0, 5.0])
        t_max = pd.Series([5.0, 10.0])
        result = compute_freeze_thaw_cycle(t_min, t_max, cycle_cfg)
        assert result.iloc[0]  # Tmin < 0 AND Tmax > 0
        assert not result.iloc[1]  # Both above 0


class TestDegreeDays:
    def test_hdd_cold_day(self, thresholds, clipping):
        t_mean = pd.Series([5.0])
        result = compute_heating_degree_days(t_mean, thresholds, clipping)
        assert result.iloc[0] == pytest.approx(13.3, abs=0.1)  # 18.3 - 5.0

    def test_hdd_warm_day(self, thresholds, clipping):
        t_mean = pd.Series([25.0])
        result = compute_heating_degree_days(t_mean, thresholds, clipping)
        assert result.iloc[0] == 0.0

    def test_cdd_warm_day(self, thresholds, clipping):
        t_mean = pd.Series([30.0])
        result = compute_cooling_degree_days(t_mean, thresholds, clipping)
        assert result.iloc[0] == pytest.approx(11.7, abs=0.1)  # 30 - 18.3

    def test_cdd_cold_day(self, thresholds, clipping):
        t_mean = pd.Series([5.0])
        result = compute_cooling_degree_days(t_mean, thresholds, clipping)
        assert result.iloc[0] == 0.0

    def test_nonneg(self, thresholds, clipping):
        t_mean = pd.Series([-10.0, 0.0, 10.0, 30.0, 40.0])
        hdd = compute_heating_degree_days(t_mean, thresholds, clipping)
        cdd = compute_cooling_degree_days(t_mean, thresholds, clipping)
        assert (hdd >= 0).all()
        assert (cdd >= 0).all()


class TestSolarThermalLoading:
    def test_bounded(self, clipping):
        rad = pd.Series([100.0, 200.0, 300.0])
        temp = pd.Series([5.0, 20.0, 35.0])
        vpd = pd.Series([0.5, 2.0, 4.0])
        result = compute_solar_thermal_loading(rad, temp, vpd, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()


class TestThermalFavorability:
    def test_bounded(self, clipping):
        temp = pd.Series([0.0, 15.0, 35.0])
        diurnal = pd.Series([5.0, 10.0, 15.0])
        rad = pd.Series([100.0, 200.0, 300.0])
        result = compute_thermal_favorability_baseline(temp, diurnal, rad, clipping)
        assert (result >= 0).all()
        assert (result <= 1).all()
