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


@pytest.mark.unit
class TestDefaultHazardConfidence:
    def test_full_coverage_yields_high_score(self) -> None:
        cov = np.ones(10)
        out = confidence.default_hazard_confidence(cov)
        assert out.shape == (10,)
        # With default scalars (source 0.85, model 0.5, etc) and full
        # coverage, all rows produce the same positive score.
        assert (out > 0.5).all()
        assert (out <= 1.0).all()
        assert np.allclose(out, out[0])

    def test_no_coverage_reduces_score(self) -> None:
        full = confidence.default_hazard_confidence(np.ones(5))
        none = confidence.default_hazard_confidence(np.zeros(5))
        assert (full > none).all()

    def test_boolean_coverage_flag_accepted(self) -> None:
        cov = np.array([True, False, True, False, True])
        out = confidence.default_hazard_confidence(cov)
        assert out.shape == (5,)
        assert out[0] > out[1]
        assert out[2] > out[3]
        assert (out >= 0.0).all() and (out <= 1.0).all()

    def test_ensemble_spread_penalty_lowers_score(self) -> None:
        cov = np.ones(5)
        no_spread = confidence.default_hazard_confidence(cov, ensemble_spread=0.0)
        with_spread = confidence.default_hazard_confidence(cov, ensemble_spread=1.0)
        assert (with_spread < no_spread).all()

    def test_source_quality_lifts_score(self) -> None:
        cov = np.ones(5)
        low = confidence.default_hazard_confidence(cov, source_quality=0.1)
        high = confidence.default_hazard_confidence(cov, source_quality=1.0)
        assert (high > low).all()
