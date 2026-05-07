"""Time-shift / lag feature kernels (pure numpy)."""

from __future__ import annotations

import numpy as np


def lag(x: np.ndarray, k: int, fill_value: float = np.nan) -> np.ndarray:
    """Shift ``x`` forward by ``k`` positions (positive ``k`` = past).

    Index ``t`` of the output is ``x[t - k]`` for ``t >= k``, otherwise
    ``fill_value``. Negative ``k`` is treated as a forward-look (future
    value at ``t - k``); the trailing positions are filled.
    """
    arr = np.asarray(x, dtype=np.float64)
    out = np.full(arr.shape, fill_value, dtype=np.float64)
    n = arr.size
    if k == 0:
        return arr.copy()
    if k > 0:
        if k < n:
            out[k:] = arr[: n - k]
    else:
        kp = -k
        if kp < n:
            out[: n - kp] = arr[kp:]
    return out


def make_lag_features(
    x: np.ndarray, lags: list[int], *, fill_value: float = np.nan,
) -> dict[int, np.ndarray]:
    """Return a dict mapping each lag ``k`` to ``lag(x, k)``."""
    return {k: lag(x, k, fill_value=fill_value) for k in lags}
