"""Unit tests for foundation/temporal/hysteresis.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import hysteresis


@pytest.mark.unit
class TestHystereticState:
    def test_basic_on_off(self) -> None:
        # Onset at 5, recovery at 1. Sequence pushes above onset, then below recovery.
        x = np.array([0.0, 3.0, 5.0, 4.0, 2.0, 0.5, 6.0])
        out = hysteresis.hysteretic_state(x, tau_on=5.0, tau_off=1.0)
        assert out.tolist() == [0, 0, 1, 1, 1, 0, 1]

    def test_in_band_holds_state(self) -> None:
        # Once ON, values between tau_off and tau_on hold the ON state.
        x = np.array([6.0, 3.0, 4.0, 0.5])
        out = hysteresis.hysteretic_state(x, tau_on=5.0, tau_off=1.0)
        assert out.tolist() == [1, 1, 1, 0]

    def test_nan_holds_state(self) -> None:
        x = np.array([6.0, np.nan, 0.0])
        out = hysteresis.hysteretic_state(x, tau_on=5.0, tau_off=1.0)
        assert out.tolist() == [1, 1, 0]

    def test_initial_state(self) -> None:
        x = np.array([3.0, 3.0])
        out = hysteresis.hysteretic_state(x, tau_on=5.0, tau_off=1.0, initial=1)
        assert out.tolist() == [1, 1]

    def test_invalid_thresholds_raise(self) -> None:
        with pytest.raises(ValueError, match=r"tau_off.*<.*tau_on"):
            hysteresis.hysteretic_state(np.array([0.0]), tau_on=1.0, tau_off=5.0)

    def test_invalid_initial_raises(self) -> None:
        with pytest.raises(ValueError, match="initial"):
            hysteresis.hysteretic_state(
                np.array([0.0]), tau_on=5.0, tau_off=1.0, initial=2,
            )
