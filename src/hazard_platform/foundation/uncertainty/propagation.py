"""Analytical and Monte Carlo uncertainty propagation."""

from __future__ import annotations

from typing import Callable

import numpy as np


def additive_variance(
    coefficients: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """Variance of ``Y = sum_i a_i * X_i`` assuming independent inputs.

    ``Var(Y) = sum_i a_i^2 * Var(X_i)``.

    Args:
        coefficients: 1-D array of additive coefficients ``a_i``.
        variances: 1-D array of input variances; same length as ``coefficients``.
    """
    a = np.asarray(coefficients, dtype=np.float64)
    v = np.asarray(variances, dtype=np.float64)
    if a.shape != v.shape:
        raise ValueError(
            f"coefficients shape {a.shape} != variances shape {v.shape}"
        )
    return float(np.sum((a ** 2) * v))


def monte_carlo_propagate(
    func: Callable[[dict[str, np.ndarray]], np.ndarray],
    samplers: dict[str, Callable[[int, np.random.Generator], np.ndarray]],
    *,
    n_samples: int = 200,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Propagate input uncertainty through ``func`` via Monte Carlo.

    Args:
        func: Callable taking a dict of named input draws (each shape
            ``(n_obs,)`` or scalar) and returning an array of shape
            ``(n_obs,)``.
        samplers: Dict mapping input name to a sampler callable. Each
            sampler takes ``(n_samples, rng)`` and returns an array of
            shape ``(n_samples, n_obs)`` or ``(n_samples,)`` for scalars.
        n_samples: Number of Monte Carlo draws.
        seed: RNG seed for reproducibility.

    Returns:
        Dict with keys ``mean``, ``std``, ``p05``, ``p50``, ``p95`` —
        each an array of shape ``(n_obs,)``.
    """
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    rng = np.random.default_rng(seed)
    draws = {name: sampler(n_samples, rng) for name, sampler in samplers.items()}
    outputs = []
    for s in range(n_samples):
        sample_inputs = {name: arr[s] for name, arr in draws.items()}
        outputs.append(np.asarray(func(sample_inputs), dtype=np.float64))
    stack = np.vstack(outputs)
    return {
        "mean": np.nanmean(stack, axis=0),
        "std": np.nanstd(stack, axis=0, ddof=1),
        "p05": np.nanpercentile(stack, 5, axis=0),
        "p50": np.nanpercentile(stack, 50, axis=0),
        "p95": np.nanpercentile(stack, 95, axis=0),
    }
