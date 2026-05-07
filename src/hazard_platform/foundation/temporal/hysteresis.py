"""Two-threshold hysteretic state machine (pure numpy).

State flips ON when ``x >= tau_on`` and OFF when ``x <= tau_off``. The
spec requires ``tau_on > tau_off`` for stable hysteresis; otherwise the
state can chatter and the function raises.
"""

from __future__ import annotations

import numpy as np


def hysteretic_state(
    x: np.ndarray,
    *,
    tau_on: float,
    tau_off: float,
    initial: int = 0,
) -> np.ndarray:
    """Run the hysteretic state machine over ``x``.

    Args:
        x: Input series (NaN holds the previous state).
        tau_on: Onset threshold; state flips to 1 when ``x >= tau_on``.
        tau_off: Recovery threshold; state flips to 0 when ``x <= tau_off``.
            Must satisfy ``tau_off < tau_on``.
        initial: Initial state (0 or 1) at ``t = -1``.

    Returns:
        Integer array of 0/1 with the same length as ``x``.
    """
    if tau_off >= tau_on:
        raise ValueError(
            f"tau_off ({tau_off}) must be < tau_on ({tau_on}) for stable hysteresis"
        )
    if initial not in (0, 1):
        raise ValueError(f"initial must be 0 or 1, got {initial}")

    arr = np.asarray(x, dtype=np.float64)
    out = np.zeros(arr.shape, dtype=np.int64)
    state = initial
    for i in range(arr.size):
        v = arr[i]
        if np.isnan(v):
            pass  # hold state
        elif v >= tau_on:
            state = 1
        elif v <= tau_off:
            state = 0
        out[i] = state
    return out
