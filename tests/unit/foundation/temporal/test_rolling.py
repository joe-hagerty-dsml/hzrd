"""Unit tests for foundation/temporal/rolling.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import rolling


@pytest.mark.unit
class TestRollingMean:
    def test_basic_window(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = rolling.rolling_mean(x, window=3)
        assert np.isnan(out[0])
        assert np.isnan(out[1])
        assert out[2] == pytest.approx(2.0)
        assert out[3] == pytest.approx(3.0)
        assert out[4] == pytest.approx(4.0)

    def test_nan_aware(self) -> None:
        x = np.array([1.0, np.nan, 3.0, 4.0])
        out = rolling.rolling_mean(x, window=3)
        # window [1, NaN, 3] => mean of {1, 3} = 2
        assert out[2] == pytest.approx(2.0)
        # window [NaN, 3, 4] => mean of {3, 4} = 3.5
        assert out[3] == pytest.approx(3.5)

    def test_window_too_large(self) -> None:
        out = rolling.rolling_mean(np.array([1.0, 2.0]), window=5)
        assert np.all(np.isnan(out))

    def test_invalid_window_raises(self) -> None:
        with pytest.raises(ValueError, match="positive int"):
            rolling.rolling_mean(np.array([1.0]), window=0)


@pytest.mark.unit
class TestRollingSum:
    def test_basic(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = rolling.rolling_sum(x, window=2)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(3.0)
        assert out[2] == pytest.approx(5.0)
        assert out[3] == pytest.approx(7.0)


@pytest.mark.unit
class TestRollingMaxMin:
    def test_max(self) -> None:
        x = np.array([1.0, 5.0, 3.0, 2.0])
        out = rolling.rolling_max(x, window=2)
        assert out[1] == pytest.approx(5.0)
        assert out[2] == pytest.approx(5.0)
        assert out[3] == pytest.approx(3.0)

    def test_min(self) -> None:
        x = np.array([5.0, 1.0, 3.0, 2.0])
        out = rolling.rolling_min(x, window=2)
        assert out[1] == pytest.approx(1.0)
        assert out[2] == pytest.approx(1.0)
        assert out[3] == pytest.approx(2.0)


@pytest.mark.unit
class TestRollingStd:
    def test_constant_series_zero_std(self) -> None:
        x = np.array([3.0, 3.0, 3.0, 3.0])
        out = rolling.rolling_std(x, window=3)
        assert out[2] == pytest.approx(0.0)

    def test_basic(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = rolling.rolling_std(x, window=3, ddof=0)
        # window [1,2,3] population std = sqrt(2/3)
        assert out[2] == pytest.approx(np.sqrt(2 / 3))


@pytest.mark.unit
class TestRollingExceedanceCount:
    def test_counts_strict_above(self) -> None:
        x = np.array([1.0, 5.0, 6.0, 4.0, 7.0])
        out = rolling.rolling_exceedance_count(x, window=3, threshold=4.0)
        # window [1,5,6] => 5,6 exceed => 2
        assert out[2] == pytest.approx(2.0)
        # window [5,6,4] => 5,6 exceed => 2 (4 is not strict)
        assert out[3] == pytest.approx(2.0)
        # window [6,4,7] => 6,7 => 2
        assert out[4] == pytest.approx(2.0)

    def test_nan_not_counted(self) -> None:
        x = np.array([1.0, np.nan, 5.0])
        out = rolling.rolling_exceedance_count(x, window=3, threshold=2.0)
        assert out[2] == pytest.approx(1.0)


@pytest.mark.unit
class TestRollingPercentile:
    def test_median(self) -> None:
        x = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        out = rolling.rolling_percentile(x, window=3, q=50.0)
        # window [1,5,3] median = 3
        assert out[2] == pytest.approx(3.0)
        # window [5,3,2] median = 3
        assert out[3] == pytest.approx(3.0)

    def test_invalid_q_raises(self) -> None:
        with pytest.raises(ValueError, match=r"q must be in"):
            rolling.rolling_percentile(np.array([1.0]), window=1, q=150.0)


@pytest.mark.unit
class TestRollingAnomaly:
    def test_basic(self) -> None:
        x = np.array([5.0, 6.0, 7.0])
        clim = np.array([4.0, 5.0, 6.0])
        out = rolling.rolling_anomaly(x, clim)
        assert out.tolist() == [1.0, 1.0, 1.0]

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            rolling.rolling_anomaly(np.array([1.0, 2.0]), np.array([1.0]))


@pytest.mark.unit
class TestRollingCumulativeExposure:
    def test_simple_cumsum(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        out = rolling.rolling_cumulative_exposure(x)
        assert out.tolist() == [1.0, 3.0, 6.0, 10.0]

    def test_fatigue_exponent(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        out = rolling.rolling_cumulative_exposure(x, exponent=2.0)
        assert out.tolist() == [1.0, 5.0, 14.0]

    def test_nan_treated_as_zero(self) -> None:
        x = np.array([1.0, np.nan, 3.0])
        out = rolling.rolling_cumulative_exposure(x)
        assert out.tolist() == [1.0, 1.0, 4.0]
