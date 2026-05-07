"""Generic quality-weighted scoring helpers."""

from __future__ import annotations

import numpy as np


def quality_weighted_score(
    components: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    clip_low: float = 0.0,
    clip_high: float = 1.0,
) -> np.ndarray:
    """Linear combination of named ``[0, 1]`` components with named weights.

    Components and weights must share the same set of keys. Output is
    clipped to ``[clip_low, clip_high]``.
    """
    missing = set(components) ^ set(weights)
    if missing:
        raise KeyError(
            f"components and weights keys differ; symmetric difference: {missing}"
        )
    shape = next(iter(components.values())).shape
    out = np.zeros(shape, dtype=np.float64)
    for name, arr in components.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != shape:
            raise ValueError(f"{name} shape {a.shape} does not match {shape}")
        out += weights[name] * a
    return np.clip(out, clip_low, clip_high)
