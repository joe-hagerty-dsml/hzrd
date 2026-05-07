"""Unit tests for foundation/temporal/persistence.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import persistence


@pytest.mark.unit
class TestConsecutiveAbove:
    def test_basic_run(self) -> None:
        x = np.array([1.0, 5.0, 6.0, 7.0, 2.0, 8.0, 9.0])
        out = persistence.consecutive_above(x, threshold=4.0)
        assert out.tolist() == [0, 1, 2, 3, 0, 1, 2]

    def test_all_below(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        out = persistence.consecutive_above(x, threshold=10.0)
        assert out.tolist() == [0, 0, 0]

    def test_nan_resets(self) -> None:
        x = np.array([5.0, 6.0, np.nan, 7.0])
        out = persistence.consecutive_above(x, threshold=4.0)
        assert out.tolist() == [1, 2, 0, 1]


@pytest.mark.unit
class TestConsecutiveBelow:
    def test_basic_run(self) -> None:
        x = np.array([10.0, 1.0, 2.0, 3.0, 9.0, 0.0])
        out = persistence.consecutive_below(x, threshold=5.0)
        assert out.tolist() == [0, 1, 2, 3, 0, 1]
