"""Unit tests for foundation/uncertainty/scoring.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.uncertainty import scoring


@pytest.mark.unit
class TestQualityWeightedScore:
    def test_basic(self) -> None:
        components = {
            "a": np.array([1.0, 0.0]),
            "b": np.array([0.0, 1.0]),
        }
        weights = {"a": 0.7, "b": 0.3}
        out = scoring.quality_weighted_score(components, weights)
        assert out[0] == pytest.approx(0.7)
        assert out[1] == pytest.approx(0.3)

    def test_clipping(self) -> None:
        components = {"a": np.array([2.0])}
        weights = {"a": 1.0}
        out = scoring.quality_weighted_score(components, weights)
        assert out[0] == pytest.approx(1.0)

    def test_key_mismatch_raises(self) -> None:
        with pytest.raises(KeyError, match="symmetric"):
            scoring.quality_weighted_score({"a": np.array([1.0])}, {"b": 1.0})

    def test_shape_mismatch_raises(self) -> None:
        components = {"a": np.array([1.0]), "b": np.array([1.0, 2.0])}
        weights = {"a": 0.5, "b": 0.5}
        with pytest.raises(ValueError, match="shape"):
            scoring.quality_weighted_score(components, weights)
