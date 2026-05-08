"""Unit tests for foundation/assimilation/kalman_like.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.assimilation import kalman_like


@pytest.mark.unit
class TestKalmanGain:
    def test_equal_variances_gives_half(self) -> None:
        K = kalman_like.kalman_gain(np.array([1.0]), np.array([1.0]))
        assert K[0] == pytest.approx(0.5)

    def test_certain_obs_gives_unity(self) -> None:
        K = kalman_like.kalman_gain(np.array([1.0]), np.array([0.0]))
        assert K[0] == pytest.approx(1.0)

    def test_certain_forecast_gives_zero(self) -> None:
        K = kalman_like.kalman_gain(np.array([0.0]), np.array([1.0]))
        assert K[0] == pytest.approx(0.0)

    def test_negative_variance_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            kalman_like.kalman_gain(np.array([-1.0]), np.array([1.0]))


@pytest.mark.unit
class TestKalmanUpdate:
    def test_pull_toward_obs_with_equal_variances(self) -> None:
        x_a = kalman_like.kalman_update(
            np.array([10.0]), np.array([20.0]),
            sigma_f=np.array([1.0]), sigma_obs=np.array([1.0]),
        )
        # K=0.5 -> x_a = 10 + 0.5 * (20 - 10) = 15
        assert x_a[0] == pytest.approx(15.0)

    def test_no_obs_keeps_forecast(self) -> None:
        x_a = kalman_like.kalman_update(
            np.array([10.0]), np.array([np.nan]),
            sigma_f=np.array([1.0]), sigma_obs=np.array([1.0]),
        )
        assert x_a[0] == pytest.approx(10.0)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            kalman_like.kalman_update(
                np.array([1.0, 2.0]), np.array([1.0]),
                sigma_f=np.array([1.0]), sigma_obs=np.array([1.0]),
            )
