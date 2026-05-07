"""Calibration scoring (skeleton).

Spec calls for a calibration_score input to confidence scoring. A full
implementation requires per-domain reliability diagrams, hold-out
verification, and per-variable calibration curves — out of scope for the
Phase 1 cross-cutting framework. This module exists so engines can import
the symbol with a stable API while we defer the real implementation.
"""

from __future__ import annotations

import numpy as np


def calibration_score_placeholder(n: int, *, value: float = 0.5) -> np.ndarray:
    """Return a constant calibration score of length ``n``.

    Replace with a real reliability/sharpness scoring routine when
    historical verification data becomes available.
    """
    if not 0.0 <= value <= 1.0:
        raise ValueError("calibration value must be in [0, 1]")
    return np.full(n, value, dtype=np.float64)
