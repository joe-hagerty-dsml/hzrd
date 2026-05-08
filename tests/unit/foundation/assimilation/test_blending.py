"""Unit tests for foundation/assimilation/blending.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.assimilation import blending


@pytest.mark.unit
class TestConfidenceWeightedBlend:
    def test_equal_confidence_average(self) -> None:
        out = blending.confidence_weighted_blend(
            np.array([10.0]), np.array([20.0]),
            obs_confidence=np.array([1.0]),
            model_confidence=np.array([1.0]),
        )
        assert out[0] == pytest.approx(15.0)

    def test_high_obs_confidence_pulls_to_obs(self) -> None:
        out = blending.confidence_weighted_blend(
            np.array([10.0]), np.array([20.0]),
            obs_confidence=np.array([0.9]),
            model_confidence=np.array([0.1]),
        )
        # w_obs = 0.9 -> x_a = 0.9 * 20 + 0.1 * 10 = 19
        assert out[0] == pytest.approx(19.0)

    def test_zero_confidences_keep_forecast(self) -> None:
        out = blending.confidence_weighted_blend(
            np.array([10.0]), np.array([20.0]),
            obs_confidence=np.array([0.0]),
            model_confidence=np.array([0.0]),
        )
        assert out[0] == pytest.approx(10.0)

    def test_nan_obs_keeps_forecast(self) -> None:
        out = blending.confidence_weighted_blend(
            np.array([10.0]), np.array([np.nan]),
            obs_confidence=np.array([1.0]),
            model_confidence=np.array([1.0]),
        )
        assert out[0] == pytest.approx(10.0)
