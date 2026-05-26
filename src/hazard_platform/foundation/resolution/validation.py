"""Validation helpers for resolution operations."""

from __future__ import annotations

import numpy as np
import pandas as pd

_REQUIRED_CROSSWALK_COLS = ("source_grid_cell_id", "target_hex_id", "area_weight")


def validate_crosswalk(crosswalk: pd.DataFrame, *, tol: float = 1e-6) -> pd.DataFrame:
    """Validate a resolution crosswalk; return it unchanged when valid.

    Checks:
        * required columns present,
        * ``area_weight`` finite and non-negative,
        * each target hex appears at most once (single source assignment),
        * weights within each source cell sum to 1.0 (within ``tol``).

    Raises:
        ValueError: on the first violated invariant.
    """
    missing = [c for c in _REQUIRED_CROSSWALK_COLS if c not in crosswalk.columns]
    if missing:
        raise ValueError(f"crosswalk missing required columns: {missing}")
    if len(crosswalk) == 0:
        return crosswalk

    w = crosswalk["area_weight"].to_numpy(dtype=np.float64)
    if not np.isfinite(w).all():
        raise ValueError("crosswalk area_weight contains non-finite values")
    if (w < 0).any():
        raise ValueError("crosswalk area_weight contains negative values")

    dup = crosswalk["target_hex_id"].duplicated().any()
    if dup:
        raise ValueError("crosswalk assigns a target hex to more than one source cell")

    sums = crosswalk.groupby("source_grid_cell_id")["area_weight"].sum().to_numpy()
    if not np.allclose(sums, 1.0, atol=tol):
        worst = float(np.max(np.abs(sums - 1.0)))
        raise ValueError(
            f"crosswalk weights per source cell must sum to 1.0; worst residual {worst:.2e}"
        )
    return crosswalk
