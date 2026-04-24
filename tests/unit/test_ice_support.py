"""Tests for ice accretion derived support builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.ice_support.config import (
    FreezingThresholdsConfig, IcingClippingConfig, IcingEfficiencyConfig,
    IcingSupportConfig, PrecipPhaseConfig,
)
from hazard_platform.features.ice_support.freezing_support_builder import (
    compute_freezing_opportunity, compute_near_freezing_flag,
    compute_near_freezing_precipitation,
)
from hazard_platform.features.ice_support.icing_baseline_builder import compute_icing_baseline
from hazard_platform.features.ice_support.icing_efficiency_builder import compute_icing_efficiency
from hazard_platform.features.ice_support.liquid_equivalent_builder import (
    compute_liquid_equivalent, compute_precipitation_phase,
)
from hazard_platform.features.ice_support.wetness_support_builder import compute_wetness_retention


@pytest.fixture
def freeze_cfg():
    return FreezingThresholdsConfig()

@pytest.fixture
def clip_cfg():
    return IcingClippingConfig()

@pytest.fixture
def eff_cfg():
    return IcingEfficiencyConfig()

@pytest.fixture
def phase_cfg():
    return PrecipPhaseConfig()


class TestFreezingOpportunity:
    def test_bounded(self, freeze_cfg, clip_cfg):
        t_mean = pd.Series([-5.0, -1.0, 0.0, 5.0, 20.0])
        t_min = pd.Series([-8.0, -3.0, -1.0, 2.0, 15.0])
        t_max = pd.Series([-2.0, 2.0, 3.0, 8.0, 25.0])
        result = compute_freezing_opportunity(t_mean, t_min, t_max, freeze_cfg, clip_cfg)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_near_freezing_highest(self, freeze_cfg, clip_cfg):
        t_mean = pd.Series([-15.0, -1.0, 20.0])
        t_min = pd.Series([-20.0, -3.0, 15.0])
        t_max = pd.Series([-10.0, 2.0, 25.0])
        result = compute_freezing_opportunity(t_mean, t_min, t_max, freeze_cfg, clip_cfg)
        assert result.iloc[1] > result.iloc[0]
        assert result.iloc[1] > result.iloc[2]

    def test_near_freezing_flag(self, freeze_cfg):
        t_mean = pd.Series([-5.0, -1.0, 0.5, 5.0])
        result = compute_near_freezing_flag(t_mean, freeze_cfg)
        assert not result.iloc[0]
        assert result.iloc[1]
        assert result.iloc[2]
        assert not result.iloc[3]


class TestNearFreezingPrecipitation:
    def test_nonneg(self, clip_cfg):
        precip = pd.Series([0.0, 5.0, 10.0])
        f_opp = pd.Series([0.0, 0.5, 0.8])
        result = compute_near_freezing_precipitation(precip, f_opp, clip_cfg)
        assert (result >= 0).all()

    def test_zero_when_no_opportunity(self, clip_cfg):
        precip = pd.Series([10.0])
        f_opp = pd.Series([0.0])
        result = compute_near_freezing_precipitation(precip, f_opp, clip_cfg)
        assert result.iloc[0] == 0.0


class TestWetnessRetention:
    def test_bounded(self, clip_cfg):
        hum = pd.Series([40.0, 80.0, 95.0])
        temp = pd.Series([-10.0, 0.0, 20.0])
        result = compute_wetness_retention(hum, temp, clip_cfg)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_peak_near_freezing(self, clip_cfg):
        hum = pd.Series([90.0, 90.0, 90.0])
        temp = pd.Series([-15.0, 0.0, 25.0])
        result = compute_wetness_retention(hum, temp, clip_cfg)
        assert result.iloc[1] > result.iloc[0]
        assert result.iloc[1] > result.iloc[2]


class TestIcingEfficiency:
    def test_bounded(self, eff_cfg, clip_cfg):
        t = pd.Series([-10.0, -1.0, 0.0, 10.0])
        h = pd.Series([50.0, 85.0, 90.0, 40.0])
        w = pd.Series([3.0, 5.0, 8.0, 25.0])
        result = compute_icing_efficiency(t, h, w, eff_cfg, clip_cfg)
        assert (result >= 0).all()
        assert (result <= 1).all()

    def test_optimal_conditions_high(self, eff_cfg, clip_cfg):
        t = pd.Series([-1.0])
        h = pd.Series([90.0])
        w = pd.Series([5.0])
        result = compute_icing_efficiency(t, h, w, eff_cfg, clip_cfg)
        assert result.iloc[0] > 0.3


class TestPrecipPhase:
    def test_all_rain_warm(self, phase_cfg):
        precip = pd.Series([10.0])
        t = pd.Series([10.0])
        result = compute_precipitation_phase(precip, t, phase_cfg)
        assert result["rain_fraction"].iloc[0] == pytest.approx(1.0)
        assert result["snow_fraction"].iloc[0] == pytest.approx(0.0)

    def test_all_snow_cold(self, phase_cfg):
        precip = pd.Series([10.0])
        t = pd.Series([-10.0])
        result = compute_precipitation_phase(precip, t, phase_cfg)
        assert result["snow_fraction"].iloc[0] == pytest.approx(1.0)

    def test_freezing_rain_band(self, phase_cfg):
        precip = pd.Series([10.0])
        t = pd.Series([-1.0])
        result = compute_precipitation_phase(precip, t, phase_cfg)
        assert result["freezing_rain_fraction"].iloc[0] > 0


class TestLiquidEquivalent:
    def test_nonneg(self, clip_cfg):
        precip = pd.Series([0.0, 5.0, 20.0])
        rain_frac = pd.Series([1.0, 0.5, 0.0])
        result = compute_liquid_equivalent(precip, rain_frac, clip_cfg)
        assert (result >= 0).all()

    def test_all_rain_equals_precip(self, clip_cfg):
        precip = pd.Series([10.0])
        rain_frac = pd.Series([1.0])
        result = compute_liquid_equivalent(precip, rain_frac, clip_cfg)
        assert result.iloc[0] == pytest.approx(10.0)

    def test_all_snow_reduced(self, clip_cfg):
        precip = pd.Series([10.0])
        rain_frac = pd.Series([0.0])
        result = compute_liquid_equivalent(precip, rain_frac, clip_cfg, snow_water_ratio=0.1)
        assert result.iloc[0] == pytest.approx(1.0)


class TestIcingBaseline:
    def test_bounded(self, clip_cfg):
        nf_p = pd.Series([0.0, 2.0, 10.0])
        eta = pd.Series([0.1, 0.5, 0.8])
        w_ret = pd.Series([0.2, 0.6, 0.9])
        result = compute_icing_baseline(nf_p, eta, w_ret, clip_cfg)
        assert (result >= 0).all()
        assert (result <= 1).all()
