"""Unit tests for foundation/uncertainty/propagation.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.uncertainty import propagation


@pytest.mark.unit
class TestAdditiveVariance:
    def test_simple(self) -> None:
        # Y = 2*X1 + 3*X2; Var(X1)=1, Var(X2)=4 => 4*1 + 9*4 = 40
        out = propagation.additive_variance(
            np.array([2.0, 3.0]), np.array([1.0, 4.0]),
        )
        assert out == pytest.approx(40.0)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            propagation.additive_variance(np.array([1.0]), np.array([1.0, 2.0]))


@pytest.mark.unit
class TestMonteCarloPropagate:
    def test_normal_input_recovers_mean(self) -> None:
        def fn(d: dict[str, np.ndarray]) -> np.ndarray:
            return d["x"] + d["y"]

        def sample_x(n: int, rng: np.random.Generator) -> np.ndarray:
            return rng.normal(loc=10.0, scale=1.0, size=(n, 3))

        def sample_y(n: int, rng: np.random.Generator) -> np.ndarray:
            return rng.normal(loc=2.0, scale=0.5, size=(n, 3))

        out = propagation.monte_carlo_propagate(
            fn, {"x": sample_x, "y": sample_y}, n_samples=2000, seed=42,
        )
        # Expected mean ~12, std ~ sqrt(1 + 0.25) = ~1.118
        assert np.allclose(out["mean"], 12.0, atol=0.1)
        assert np.allclose(out["std"], np.sqrt(1.25), atol=0.1)

    def test_too_few_samples_raises(self) -> None:
        def fn(d: dict[str, np.ndarray]) -> np.ndarray:
            return d["x"]
        with pytest.raises(ValueError, match=">= 2"):
            propagation.monte_carlo_propagate(
                fn, {"x": lambda n, r: r.normal(0, 1, (n, 1))}, n_samples=1,
            )
