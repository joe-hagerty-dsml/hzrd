"""Tests for wet snow accretion precursor builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.snow_support.config import (
    PrecipPhaseConfig, SnowClippingConfig, SnowDensityConfig,
    StickingEfficiencyConfig, WetSnowTempConfig,
)
from hazard_platform.features.snow_support.snow_derived_builder import (
    compute_precip_phase, compute_radial_snow_baseline, compute_snow_density,
    compute_sticking_efficiency, compute_wet_snow_precip, compute_wet_snow_temp_band,
    compute_wetness_retention,
)


@pytest.fixture
def clip():
    return SnowClippingConfig()


class TestWetSnowTempBand:
    def test_bounded(self, clip):
        t = pd.Series([-15.0, -1.0, 0.5, 5.0, 25.0])
        r = compute_wet_snow_temp_band(t, WetSnowTempConfig(), clip)
        assert (r >= 0).all() and (r <= 1).all()

    def test_peak_near_wet_temp(self, clip):
        t = pd.Series([-10.0, 0.5, 20.0])
        r = compute_wet_snow_temp_band(t, WetSnowTempConfig(), clip)
        assert r.iloc[1] > r.iloc[0] and r.iloc[1] > r.iloc[2]


class TestPrecipPhase:
    def test_warm_all_rain(self):
        r = compute_precip_phase(pd.Series([10.0]), PrecipPhaseConfig())
        assert r["rain_fraction"].iloc[0] == pytest.approx(1.0)
        assert r["snow_fraction"].iloc[0] == pytest.approx(0.0)

    def test_cold_all_snow(self):
        r = compute_precip_phase(pd.Series([-10.0]), PrecipPhaseConfig())
        assert r["snow_fraction"].iloc[0] == pytest.approx(1.0)

    def test_sum_to_one(self):
        r = compute_precip_phase(pd.Series([0.0, -1.0, 1.0]), PrecipPhaseConfig())
        total = r["rain_fraction"] + r["snow_fraction"]
        assert ((total - 1.0).abs() < 0.001).all()


class TestWetSnowPrecip:
    def test_nonneg(self):
        r = compute_wet_snow_precip(pd.Series([0.0, 5.0, 10.0]), pd.Series([0.5, 0.8, 0.3]), pd.Series([0.9, 0.5, 0.1]))
        assert (r >= 0).all()

    def test_zero_when_no_snow(self):
        r = compute_wet_snow_precip(pd.Series([10.0]), pd.Series([0.0]), pd.Series([1.0]))
        assert r.iloc[0] == 0.0


class TestStickingEfficiency:
    def test_bounded(self, clip):
        wb = pd.Series([0.0, 0.5, 1.0])
        rh = pd.Series([50.0, 80.0, 95.0])
        w = pd.Series([1.0, 4.0, 25.0])
        r = compute_sticking_efficiency(wb, rh, w, StickingEfficiencyConfig(), clip)
        assert (r >= 0).all() and (r <= 1).all()


class TestWetnessRetention:
    def test_bounded(self, clip):
        rh = pd.Series([40.0, 80.0, 95.0])
        wb = pd.Series([0.0, 0.5, 1.0])
        r = compute_wetness_retention(rh, wb, clip)
        assert (r >= 0).all() and (r <= 1).all()


class TestRadialBaseline:
    def test_bounded(self, clip):
        wp = pd.Series([0.0, 2.0, 10.0])
        st = pd.Series([0.1, 0.5, 0.8])
        wr = pd.Series([0.2, 0.6, 0.9])
        r = compute_radial_snow_baseline(wp, st, wr, clip)
        assert (r >= 0).all() and (r <= 1).all()


class TestSnowDensity:
    def test_bounded(self):
        cfg = SnowDensityConfig()
        t = pd.Series([-20.0, 0.0, 15.0])
        rh = pd.Series([50.0, 90.0, 40.0])
        r = compute_snow_density(t, rh, cfg)
        assert (r >= cfg.rho_min_kg_m3).all() and (r <= cfg.rho_max_kg_m3).all()

    def test_densest_near_freezing(self):
        cfg = SnowDensityConfig()
        t = pd.Series([-20.0, 0.0, 20.0])
        rh = pd.Series([80.0, 80.0, 80.0])
        r = compute_snow_density(t, rh, cfg)
        assert r.iloc[1] > r.iloc[0] and r.iloc[1] > r.iloc[2]
