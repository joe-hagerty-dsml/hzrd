"""Unit tests for foundation/moisture/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.moisture import kernels


@pytest.mark.unit
class TestWetnessIndicator:
    def test_rh_threshold(self) -> None:
        out = kernels.wetness_indicator(
            np.array([70.0, 80.0, 95.0]), np.array([0.0, 0.0, 0.0]),
            rh_wet_threshold_pct=80.0, precip_wet_threshold_mm=0.1,
        )
        assert out.tolist() == [0, 1, 1]

    def test_precip_only(self) -> None:
        out = kernels.wetness_indicator(
            np.array([50.0]), np.array([1.0]),
            rh_wet_threshold_pct=80.0, precip_wet_threshold_mm=0.1,
        )
        assert out.tolist() == [1]

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            kernels.wetness_indicator(
                np.array([1.0]), np.array([1.0, 2.0]),
                rh_wet_threshold_pct=80.0, precip_wet_threshold_mm=0.1,
            )


@pytest.mark.unit
class TestTimeOfWetness:
    def test_basic(self) -> None:
        w = np.array([0, 1, 1, 0, 1])
        out = kernels.time_of_wetness(w, window=3)
        # window [0,1,1] -> 2/3
        assert out[2] == pytest.approx(2 / 3)
        # window [1,1,0] -> 2/3
        assert out[3] == pytest.approx(2 / 3)
        # window [1,0,1] -> 2/3
        assert out[4] == pytest.approx(2 / 3)


@pytest.mark.unit
class TestWetDryCycleCount:
    def test_alternating(self) -> None:
        w = np.array([0, 1, 0, 1, 0, 1, 0])
        out = kernels.wet_dry_cycle_count(w, window=4)
        # Each row computes flips in trailing window of 4 samples.
        # flips[i]: 0,1,1,1,1,1,1 (1 if w[i]!=w[i-1] for i>=1)
        # window at idx 3: flips[0..3]=[0,1,1,1] -> sum=3
        assert out[3] == pytest.approx(3.0)

    def test_no_transitions(self) -> None:
        w = np.array([1, 1, 1, 1, 1])
        out = kernels.wet_dry_cycle_count(w, window=3)
        assert out[2] == pytest.approx(0.0)

    def test_window_too_small_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 2"):
            kernels.wet_dry_cycle_count(np.array([0, 1]), window=1)


@pytest.mark.unit
class TestHumidityPersistence:
    def test_uses_rolling_mean(self) -> None:
        rh = np.array([60.0, 80.0, 100.0])
        out = kernels.humidity_persistence(rh, window=3)
        assert out[2] == pytest.approx(80.0)


@pytest.mark.unit
class TestDewpointProxy:
    def test_saturation_equals_air(self) -> None:
        out = kernels.dewpoint_proxy(np.array([20.0]), np.array([100.0]))
        assert out[0] == pytest.approx(20.0)

    def test_dry_lower_than_air(self) -> None:
        out = kernels.dewpoint_proxy(np.array([20.0]), np.array([50.0]))
        # T_dew = 20 - (100 - 50)/5 = 10
        assert out[0] == pytest.approx(10.0)


@pytest.mark.unit
class TestCondensationFavorability:
    def test_high_rh_low_dew_diff_high_score(self) -> None:
        out = kernels.condensation_favorability(
            rh_pct=np.array([95.0, 50.0]),
            t_air_minus_dew_c=np.array([0.5, 5.0]),
            wind_mps=np.array([1.0, 8.0]),
            sw_in_w_m2=np.array([100.0, 800.0]),
            rh_coef=2.0, temp_diff_coef=0.5,
            wind_coef=0.5, radiation_coef=1.0, intercept=-1.5,
        )
        assert out[0] > out[1]
        assert np.all((out >= 0.0) & (out <= 1.0))


@pytest.mark.unit
class TestSurfaceRetention:
    def test_dry_zero(self) -> None:
        out = kernels.surface_retention(
            wetness=np.array([0.0]), rh_pct=np.array([100.0]),
            wind_mps=np.array([0.0]), sw_in_w_m2=np.array([0.0]),
            canopy_fraction=np.array([0.5]), canopy_weight=0.3,
        )
        assert out[0] == pytest.approx(0.0)

    def test_high_when_wet_humid_calm_shaded(self) -> None:
        out = kernels.surface_retention(
            wetness=np.array([1.0]), rh_pct=np.array([100.0]),
            wind_mps=np.array([0.0]), sw_in_w_m2=np.array([0.0]),
            canopy_fraction=np.array([1.0]), canopy_weight=0.3,
        )
        assert out[0] == pytest.approx(1.0)


@pytest.mark.unit
class TestDryingRateProxy:
    def test_high_when_dry_windy_sunny_warm(self) -> None:
        out = kernels.drying_rate_proxy(
            vpd_kpa=np.array([3.0, 0.1]),
            wind_mps=np.array([12.0, 1.0]),
            sw_in_w_m2=np.array([800.0, 50.0]),
            t_surface_c=np.array([28.0, 5.0]),
            vpd_coef=2.0, wind_coef=0.5, radiation_coef=1.0,
            temp_coef=0.5, intercept=-1.0,
        )
        assert out[0] > out[1]
        assert np.all((out >= 0.0) & (out <= 1.0))


@pytest.mark.unit
class TestWetDryCycleCountPanels:
    """Time differencing must run along the last axis, not the first.

    ``flips[1:] = w[1:] != w[:-1]`` reads correctly for a single series
    but silently compares cell *i* against cell *i-1* when handed a
    ``(n_cells, n_steps)`` panel, which is exactly the shape the
    panelized hazard pipelines pass.
    """

    def test_one_row_panel_matches_the_flat_series(self) -> None:
        rng = np.random.default_rng(17)
        w = (rng.random(60) < 0.5).astype(np.float64)
        np.testing.assert_array_equal(
            kernels.wet_dry_cycle_count(w[None, :], window=7)[0],
            kernels.wet_dry_cycle_count(w, window=7),
        )

    def test_rows_are_independent(self) -> None:
        rng = np.random.default_rng(18)
        panel = (rng.random((4, 50)) < 0.5).astype(np.float64)
        got = kernels.wet_dry_cycle_count(panel, window=7)
        assert got.shape == panel.shape
        for i in range(panel.shape[0]):
            np.testing.assert_array_equal(
                got[i], kernels.wet_dry_cycle_count(panel[i], window=7),
            )

    def test_a_constant_row_next_to_a_flipping_row_stays_zero(self) -> None:
        """The first-axis bug would leak the flipping row into this one."""
        panel = np.vstack([
            np.zeros(20),
            np.tile([0.0, 1.0], 10),
        ])
        got = kernels.wet_dry_cycle_count(panel, window=5)
        assert np.nansum(got[0]) == 0.0
        assert np.nansum(got[1]) > 0.0

    def test_empty_panel_keeps_its_shape(self) -> None:
        got = kernels.wet_dry_cycle_count(np.zeros((3, 0)), window=5)
        assert got.shape == (3, 0)
