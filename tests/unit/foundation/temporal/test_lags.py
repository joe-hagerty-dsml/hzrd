"""Unit tests for foundation/temporal/lags.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import lags


@pytest.mark.unit
class TestLag:
    def test_positive_shift(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = lags.lag(x, k=1)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(1.0)
        assert out[2] == pytest.approx(2.0)
        assert out[3] == pytest.approx(3.0)

    def test_negative_shift_forward_look(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = lags.lag(x, k=-1)
        assert out[0] == pytest.approx(2.0)
        assert out[2] == pytest.approx(4.0)
        assert np.isnan(out[3])

    def test_zero_shift_returns_copy(self) -> None:
        x = np.array([1.0, 2.0])
        out = lags.lag(x, k=0)
        assert out is not x
        assert out.tolist() == [1.0, 2.0]

    def test_shift_beyond_length_all_fill(self) -> None:
        x = np.array([1.0, 2.0])
        out = lags.lag(x, k=5, fill_value=0.0)
        assert out.tolist() == [0.0, 0.0]


@pytest.mark.unit
class TestMakeLagFeatures:
    def test_returns_dict(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        out = lags.make_lag_features(x, [1, 2])
        assert set(out.keys()) == {1, 2}
        assert out[1][1] == pytest.approx(1.0)
        assert out[2][2] == pytest.approx(1.0)
