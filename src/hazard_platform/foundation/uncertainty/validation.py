"""Input validation for uncertainty kernels."""

from __future__ import annotations

import numpy as np


def require_unit_interval(arr: np.ndarray, *, name: str) -> None:
    """Raise ValueError if any element of ``arr`` lies outside ``[0, 1]``."""
    a = np.asarray(arr, dtype=np.float64)
    finite = a[~np.isnan(a)]
    if finite.size and (finite.min() < 0.0 or finite.max() > 1.0):
        raise ValueError(
            f"{name} must lie in [0, 1] (observed range "
            f"[{finite.min()}, {finite.max()}])"
        )
