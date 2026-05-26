"""Mass / area conservation checks for resolution transforms.

For *extensive* quantities (precipitation totals, fluxes) an
apportioning downscale must preserve the source total: distributing a source
cell's value ``v`` to its child hexes by ``area_weight`` (which sum to 1.0)
gives child values whose ``area_weight``-weighted sum returns ``v``. These
helpers quantify and assert that residual.

*Intensive* quantities (temperature, RH) are not conserved this way — they use
point/area means — so callers should only conservation-check extensive vars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def conservation_residuals(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    variable: str,
    source_id_col: str = "source_grid_cell_id",
    weight_col: str = "area_weight",
    before_id_col: str = "grid_cell_id",
) -> pd.DataFrame:
    """Per-source-cell absolute residual between source value and reaggregated children.

    Args:
        before: Source frame with ``before_id_col`` + ``variable``.
        after: Downscaled hex frame carrying ``source_id_col``, ``weight_col``,
            and ``variable``.
        variable: Value column name (present on both frames).
        source_id_col / weight_col / before_id_col: Column names.

    Returns:
        DataFrame indexed by source cell with columns ``source_value``,
        ``reaggregated``, ``residual`` (absolute).
    """
    src = before.set_index(before_id_col)[variable].astype(float)
    weighted = after[weight_col].to_numpy(dtype=np.float64) * after[variable].to_numpy(
        dtype=np.float64
    )
    reagg = (
        pd.Series(weighted, index=after[source_id_col].to_numpy())
        .groupby(level=0)
        .sum()
    )
    joined = pd.DataFrame({"source_value": src}).join(
        reagg.rename("reaggregated"), how="inner"
    )
    joined["residual"] = (joined["source_value"] - joined["reaggregated"]).abs()
    return joined


def max_residual(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    variable: str,
    **kwargs,
) -> float:
    """Largest absolute per-source-cell conservation residual (0.0 if no overlap)."""
    res = conservation_residuals(before, after, variable=variable, **kwargs)
    if len(res) == 0:
        return 0.0
    return float(res["residual"].max())


def validate_mass_conservation(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    variable: str,
    tol: float = 1e-3,
    **kwargs,
) -> bool:
    """Return True iff the worst per-source-cell residual is within ``tol``."""
    return max_residual(before, after, variable=variable, **kwargs) <= tol
