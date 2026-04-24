"""Unit tests for individual dynamic-release / line-slap builders (Section 5G)."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.dynamic_release_support.asymmetric_loading_builder import (
    compute_asymmetric_loading_support,
)
from hazard_platform.features.dynamic_release_support.config import (
    AsymmetricLoadingConfig, CrosswindProxyConfig, DynamicExcitationConfig,
    DynamicReleaseClippingConfig, DynamicReleaseTemperatureConfig,
    LineSlapBaselineConfig, ReboundOpportunityConfig, RecentReleaseConfig,
    ReleaseTransitionConfig, WindExcitationConfig,
)
from hazard_platform.features.dynamic_release_support.dynamic_excitation_builder import (
    compute_dynamic_excitation_support,
)
from hazard_platform.features.dynamic_release_support.line_slap_baseline_builder import (
    compute_line_slap_favorability_baseline,
)
from hazard_platform.features.dynamic_release_support.rebound_opportunity_builder import (
    compute_rebound_opportunity_support,
)
from hazard_platform.features.dynamic_release_support.recent_release_builder import (
    compute_recent_release_support,
)
from hazard_platform.features.dynamic_release_support.release_transition_builder import (
    compute_dynamic_release_temperature_support,
    compute_release_transition_support,
)
from hazard_platform.features.dynamic_release_support.wind_variability_builder import (
    compute_crosswind_proxy, compute_wind_direction_variability,
    compute_wind_excitation_support,
)


@pytest.fixture
def clip():
    return DynamicReleaseClippingConfig()


def _daily(cell, start_date, col, values):
    return pd.DataFrame([
        {"h3_index_res9": cell,
         "date": start_date + datetime.timedelta(days=i),
         col: v}
        for i, v in enumerate(values)
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Wind variability / excitation / crosswind
# ═══════════════════════════════════════════════════════════════════════════


class TestWindVariability:
    def test_constant_direction_has_zero_variability(self, clip):
        df = _daily("a", datetime.date(2021, 1, 1),
                    "wind_direction_deg", [180.0] * 14)
        out = compute_wind_direction_variability(df, WindExcitationConfig(), clip)
        assert (out["wind_direction_variability"] < 0.01).all()

    def test_random_direction_has_positive_variability(self, clip):
        rng = np.random.default_rng(42)
        df = _daily("a", datetime.date(2021, 1, 1),
                    "wind_direction_deg",
                    rng.uniform(0, 360, 14).tolist())
        out = compute_wind_direction_variability(df, WindExcitationConfig(), clip)
        # Last (fully-populated) window should have meaningful variability
        assert out["wind_direction_variability"].iloc[-1] > 0.2

    def test_bounded(self, clip):
        rng = np.random.default_rng(7)
        df = _daily("a", datetime.date(2021, 1, 1),
                    "wind_direction_deg",
                    rng.uniform(0, 360, 20).tolist())
        out = compute_wind_direction_variability(df, WindExcitationConfig(), clip)
        v = out["wind_direction_variability"]
        assert (v >= 0).all() and (v <= 1).all()


class TestWindExcitation:
    def test_bounded_and_monotonic(self, clip):
        speeds = _daily("a", datetime.date(2021, 1, 1),
                        "wind_speed_mps", [2.0, 8.0, 16.0, 24.0])
        gust = pd.DataFrame({"h3_index_res9": ["a"], "gust_factor": [1.4]})
        var = _daily("a", datetime.date(2021, 1, 1),
                     "wind_direction_variability", [0.3, 0.3, 0.3, 0.3])
        out = compute_wind_excitation_support(
            speeds, gust, var, WindExcitationConfig(), clip,
        )
        e = out["wind_excitation_support"].values
        assert (e >= 0).all() and (e <= 1).all()
        assert np.all(np.diff(e) >= 0)


class TestCrosswindProxy:
    def test_bounded(self, clip):
        speeds = _daily("a", datetime.date(2021, 1, 1),
                        "wind_speed_mps", [1.0, 5.0, 15.0])
        var = _daily("a", datetime.date(2021, 1, 1),
                     "wind_direction_variability", [0.1, 0.5, 0.9])
        out = compute_crosswind_proxy(speeds, var, CrosswindProxyConfig(), clip)
        v = out["crosswind_support_proxy"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_low_wind_suppressed(self, clip):
        speeds = _daily("a", datetime.date(2021, 1, 1),
                        "wind_speed_mps", [0.5])
        var = _daily("a", datetime.date(2021, 1, 1),
                     "wind_direction_variability", [0.9])
        out = compute_crosswind_proxy(speeds, var, CrosswindProxyConfig(), clip)
        # High variability alone still contributes, but speed gate removes the
        # speed term — so output should be partial, not max
        assert out["crosswind_support_proxy"].iloc[0] < 0.7


# ═══════════════════════════════════════════════════════════════════════════
# Temperature / release transition
# ═══════════════════════════════════════════════════════════════════════════


class TestDynamicReleaseTemperature:
    def test_bounded(self, clip):
        start = datetime.date(2021, 1, 1)
        tt = _daily("a", start, "transition_magnitude", [0.1, 0.5, 0.8])
        af = pd.DataFrame([
            {"h3_index_res9": "a",
             "date": start + datetime.timedelta(days=i),
             "above_freezing_flag": bool(i),
             "above_freezing_margin_c": float(i)}
            for i in range(3)
        ])
        fe = _daily("a", start, "wet_band_exit_support", [0.0, 0.4, 0.6])
        out = compute_dynamic_release_temperature_support(
            tt, af, fe, DynamicReleaseTemperatureConfig(), clip,
        )
        v = out["dynamic_release_temperature_support"]
        assert (v >= 0).all() and (v <= 1).all()


class TestReleaseTransition:
    def test_bounded_and_monotonic(self, clip):
        start = datetime.date(2021, 1, 1)
        tt = _daily("a", start, "transition_magnitude", [0.1, 0.5, 0.9])
        fe = _daily("a", start, "wet_band_exit_support", [0.1, 0.5, 0.9])
        shed = _daily("a", start, "shedding_probability", [0.1, 0.5, 0.9])
        out = compute_release_transition_support(
            tt, fe, shed, ReleaseTransitionConfig(), clip,
        )
        v = out["release_transition_support"].values
        assert (v >= 0).all() and (v <= 1).all()
        assert np.all(np.diff(v) > 0)


# ═══════════════════════════════════════════════════════════════════════════
# Recent release
# ═══════════════════════════════════════════════════════════════════════════


class TestRecentRelease:
    def test_bounded(self, clip):
        start = datetime.date(2021, 1, 1)
        shed = pd.DataFrame([
            {"h3_index_res9": "a",
             "date": start + datetime.timedelta(days=i),
             "shedding_intensity": v}
            for i, v in enumerate([0.1, 0.5, 0.9, 0.2, 0.4])
        ])
        ice = _daily("a", start, "ice_hazard_index",
                     [0.8, 0.6, 0.3, 0.3, 0.3])
        snow = _daily("a", start, "snow_hazard_index",
                      [0.7, 0.2, 0.1, 0.1, 0.1])
        out = compute_recent_release_support(
            shed, ice, snow, RecentReleaseConfig(), clip,
        )
        v = out["recent_release_support"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_state_drops_produce_signal(self, clip):
        start = datetime.date(2021, 1, 1)
        shed = _daily("a", start, "shedding_intensity", [0.0, 0.0, 0.0])
        # Ice drops from 0.9 to 0 in one step
        ice = _daily("a", start, "ice_hazard_index", [0.9, 0.0, 0.0])
        snow = _daily("a", start, "snow_hazard_index", [0.0, 0.0, 0.0])
        out = compute_recent_release_support(
            shed, ice, snow, RecentReleaseConfig(window_days=3), clip,
        )
        # After the drop, at least one row should reflect it
        assert out["recent_release_support"].max() > 0.1


# ═══════════════════════════════════════════════════════════════════════════
# Asymmetric loading
# ═══════════════════════════════════════════════════════════════════════════


class TestAsymmetricLoading:
    def test_both_states_maximize_mixed_presence(self, clip):
        start = datetime.date(2021, 1, 1)
        ice = _daily("a", start, "ice_hazard_index", [0.8])
        snow = _daily("a", start, "snow_hazard_index", [0.6])
        rt = _daily("a", start, "release_transition_support", [0.5])
        out = compute_asymmetric_loading_support(
            ice, snow, rt, AsymmetricLoadingConfig(), clip,
        )
        assert out["asymmetric_loading_support"].iloc[0] > 0.3

    def test_floor_zeroes_low_combined_state(self, clip):
        start = datetime.date(2021, 1, 1)
        ice = _daily("a", start, "ice_hazard_index", [0.0])
        snow = _daily("a", start, "snow_hazard_index", [0.0])
        rt = _daily("a", start, "release_transition_support", [0.9])
        out = compute_asymmetric_loading_support(
            ice, snow, rt, AsymmetricLoadingConfig(), clip,
        )
        assert out["asymmetric_loading_support"].iloc[0] == 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Dynamic excitation
# ═══════════════════════════════════════════════════════════════════════════


class TestDynamicExcitation:
    def test_bounded(self, clip):
        start = datetime.date(2021, 1, 1)
        spd = _daily("a", start, "wind_speed_mps", [2.0, 10.0, 25.0])
        gust = pd.DataFrame({"h3_index_res9": ["a"], "gust_factor": [1.5]})
        var = _daily("a", start, "wind_direction_variability",
                     [0.1, 0.5, 0.9])
        out = compute_dynamic_excitation_support(
            spd, gust, var, DynamicExcitationConfig(), clip,
        )
        v = out["dynamic_excitation_support"]
        assert (v >= 0).all() and (v <= 1).all()


# ═══════════════════════════════════════════════════════════════════════════
# Rebound + line slap baseline
# ═══════════════════════════════════════════════════════════════════════════


class TestRebound:
    def test_bounded(self, clip):
        start = datetime.date(2021, 1, 1)
        rr = _daily("a", start, "recent_release_support", [0.1, 0.5, 0.9])
        de = _daily("a", start, "dynamic_excitation_support", [0.3, 0.3, 0.3])
        al = _daily("a", start, "asymmetric_loading_support", [0.2, 0.2, 0.2])
        out = compute_rebound_opportunity_support(
            rr, de, al, ReboundOpportunityConfig(), clip,
        )
        v = out["rebound_opportunity_support"]
        assert (v >= 0).all() and (v <= 1).all()


class TestLineSlapBaseline:
    def _supports(self, values):
        start = datetime.date(2021, 1, 1)
        dates = [start + datetime.timedelta(days=i) for i in range(3)]

        def frame(col, v):
            return pd.DataFrame([
                {"h3_index_res9": "a", "date": d, col: x}
                for d, x in zip(dates, v)
            ])
        return (
            frame("recent_release_support", values),
            frame("release_transition_support", values),
            frame("asymmetric_loading_support", values),
            frame("dynamic_excitation_support", values),
            frame("rebound_opportunity_support", values),
        )

    def test_bounded(self, clip):
        rr, rt, al, de, rb = self._supports([0.1, 0.5, 0.9])
        out = compute_line_slap_favorability_baseline(
            rr, rt, al, de, rb, LineSlapBaselineConfig(), clip,
        )
        v = out["line_slap_favorability_baseline"]
        assert (v >= 0).all() and (v <= 1).all()

    def test_monotonic_in_inputs(self, clip):
        rr, rt, al, de, rb = self._supports([0.1, 0.5, 0.9])
        out = compute_line_slap_favorability_baseline(
            rr, rt, al, de, rb, LineSlapBaselineConfig(), clip,
        )
        vals = out["line_slap_favorability_baseline"].values
        assert np.all(np.diff(vals) > 0)
