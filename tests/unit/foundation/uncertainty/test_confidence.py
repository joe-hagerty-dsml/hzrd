"""Unit tests for foundation/uncertainty/confidence.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.uncertainty import confidence


def _full_set(value: float, n: int = 4) -> dict[str, np.ndarray]:
    return {
        "source_quality": np.full(n, value),
        "spatial_coverage": np.full(n, value),
        "temporal_coverage": np.full(n, value),
        "observation_density": np.full(n, value),
        "model_calibration": np.full(n, value),
        "interpolation_penalty": np.full(n, value),
        "ensemble_spread_penalty": np.full(n, value),
    }


@pytest.mark.unit
class TestConfidenceScore:
    def test_all_max_quality_scores_high(self) -> None:
        kw = _full_set(1.0)
        kw["interpolation_penalty"] = np.zeros(4)
        kw["ensemble_spread_penalty"] = np.zeros(4)
        out = confidence.confidence_score(**kw)
        # Sum of positive weights = 0.85, so without penalties => 0.85
        assert np.allclose(out, 0.85)

    def test_max_penalties_drag_down(self) -> None:
        kw = _full_set(0.0)
        kw["interpolation_penalty"] = np.ones(4)
        kw["ensemble_spread_penalty"] = np.ones(4)
        out = confidence.confidence_score(**kw)
        # All positives 0, both penalties full => clipped to 0.
        assert np.allclose(out, 0.0)

    def test_clipped_to_unit_interval(self) -> None:
        kw = _full_set(2.0)  # outside [0,1] but should still clip
        out = confidence.confidence_score(**kw)
        assert np.all(out >= 0.0)
        assert np.all(out <= 1.0)

    def test_shape_mismatch_raises(self) -> None:
        kw = _full_set(0.5)
        kw["temporal_coverage"] = np.full(3, 0.5)  # wrong length
        with pytest.raises(ValueError, match="shape"):
            confidence.confidence_score(**kw)
