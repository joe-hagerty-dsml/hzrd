"""Unit tests for foundation/uncertainty/ensemble.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.uncertainty import ensemble


@pytest.mark.unit
class TestEnsembleMean:
    def test_basic(self) -> None:
        members = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = ensemble.ensemble_mean(members)
        assert out.tolist() == [3.0, 4.0]

    def test_nan_dropped(self) -> None:
        members = np.array([[1.0, np.nan], [np.nan, 4.0]])
        out = ensemble.ensemble_mean(members)
        assert out.tolist() == [1.0, 4.0]

    def test_requires_2d(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            ensemble.ensemble_mean(np.array([1.0, 2.0]))


@pytest.mark.unit
class TestEnsembleSpread:
    def test_basic(self) -> None:
        members = np.array([[1.0, 1.0], [3.0, 1.0], [5.0, 1.0]])
        out = ensemble.ensemble_spread(members, ddof=1)
        # col 0: std of [1,3,5] sample = 2.0
        assert out[0] == pytest.approx(2.0)
        assert out[1] == pytest.approx(0.0)

    def test_insufficient_returns_nan(self) -> None:
        members = np.array([[1.0]])
        out = ensemble.ensemble_spread(members, ddof=1)
        assert np.isnan(out[0])


@pytest.mark.unit
class TestEnsembleQuantiles:
    def test_basic(self) -> None:
        members = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        out = ensemble.ensemble_quantiles(members, [0.0, 0.5, 1.0])
        assert out.shape == (3, 1)
        assert out[0, 0] == pytest.approx(1.0)
        assert out[1, 0] == pytest.approx(3.0)
        assert out[2, 0] == pytest.approx(5.0)

    def test_invalid_quantile_raises(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            ensemble.ensemble_quantiles(np.array([[1.0]]), [1.5])


@pytest.mark.unit
class TestExceedanceProbability:
    def test_basic(self) -> None:
        members = np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [10.0, 4.0]])
        out = ensemble.ensemble_exceedance_probability(members, threshold=4.0)
        # col 0: only 10>4 => 1/4
        assert out[0] == pytest.approx(0.25)
        # col 1: 5,6,7>4 => 3/4
        assert out[1] == pytest.approx(0.75)

    def test_all_nan_column(self) -> None:
        members = np.array([[np.nan, 1.0], [np.nan, 2.0]])
        out = ensemble.ensemble_exceedance_probability(members, threshold=0.5)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(1.0)
