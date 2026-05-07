"""Consecutive-state persistence counters (pure numpy).

At each timestep ``t``, return the count of consecutive samples
(including ``t``) that satisfy a comparison against ``threshold``.
The count resets to zero on the first sample that fails.

This is the canonical implementation of the spec's

    P_tau(t) = number of consecutive prior+including timesteps with X(t-i) > tau
"""

from __future__ import annotations

import numpy as np


def _consecutive_run(flags: np.ndarray) -> np.ndarray:
    """Per-position count of the current True-run length.

    NaN flags reset the run (treated as failure).
    """
    out = np.zeros(flags.shape, dtype=np.int64)
    run = 0
    for i in range(flags.size):
        run = run + 1 if flags[i] else 0
        out[i] = run
    return out


def consecutive_above(x: np.ndarray, threshold: float) -> np.ndarray:
    """Consecutive timesteps with ``x > threshold``.

    NaN inputs reset the run.
    """
    arr = np.asarray(x, dtype=np.float64)
    flags = (arr > threshold) & ~np.isnan(arr)
    return _consecutive_run(flags)


def consecutive_below(x: np.ndarray, threshold: float) -> np.ndarray:
    """Consecutive timesteps with ``x < threshold``.

    NaN inputs reset the run.
    """
    arr = np.asarray(x, dtype=np.float64)
    flags = (arr < threshold) & ~np.isnan(arr)
    return _consecutive_run(flags)
