"""Response curves (1D sweeps) and response surfaces (2D grids).

Where :mod:`drivers` answers "how sensitive is H to x near the baseline?",
this module answers "how does H actually move as x sweeps across its full
physical range?". Useful for spotting non-monotonic responses, regime
changes (e.g. drought collapsing once VPD crosses a threshold), and for
2D interaction effects via the response surfaces.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.sensitivity.drivers import (
    HazardRunner,
    _aggregate,
)
from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest,
    ParameterSpec,
)

logger = logging.getLogger(__name__)


def _frame_for_source(
    param: ParameterSpec, met: pd.DataFrame, support: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    if param.source == "met":
        return met, "met"
    if param.source in ("support", "chem"):
        return support, "support"
    raise ValueError(f"unknown source {param.source!r}")


def _set_column_to(df: pd.DataFrame, col: str, value: float) -> pd.DataFrame:
    if col not in df.columns:
        raise KeyError(f"column {col!r} not on input frame; columns={list(df.columns)}")
    out = df.copy()
    out[col] = float(value)
    return out


def response_curve(
    param: ParameterSpec,
    runner: HazardRunner,
    output_col: str,
    met: pd.DataFrame,
    support: pd.DataFrame,
    *,
    n_points: int = 11,
) -> pd.DataFrame:
    """Sweep ``param`` across ``[low, high]``, record aggregated H per step."""
    xs = np.linspace(param.low, param.high, n_points)
    target_label = _frame_for_source(param, met, support)[1]
    records = []
    for x in xs:
        if target_label == "met":
            m = _set_column_to(met, param.name, float(x)); s = support
        else:
            m = met; s = _set_column_to(support, param.name, float(x))
        H = _aggregate(runner(m, s), output_col)
        records.append({"x": float(x), "H": H})
    df = pd.DataFrame(records)
    df["parameter"] = param.name
    df["units"] = param.units
    return df


def response_surface(
    p1: ParameterSpec, p2: ParameterSpec,
    runner: HazardRunner,
    output_col: str,
    met: pd.DataFrame,
    support: pd.DataFrame,
    *,
    n_grid: int = 9,
) -> pd.DataFrame:
    """Build a 2D (p1 × p2) grid of H values for a heatmap / contour plot."""
    xs = np.linspace(p1.low, p1.high, n_grid)
    ys = np.linspace(p2.low, p2.high, n_grid)
    records = []
    for x in xs:
        for y in ys:
            m, s = met, support
            if p1.source == "met":
                m = _set_column_to(m, p1.name, float(x))
            else:
                s = _set_column_to(s, p1.name, float(x))
            if p2.source == "met":
                m = _set_column_to(m, p2.name, float(y))
            else:
                s = _set_column_to(s, p2.name, float(y))
            H = _aggregate(runner(m, s), output_col)
            records.append({"p1": float(x), "p2": float(y), "H": H})
    df = pd.DataFrame(records)
    df["p1_name"] = p1.name
    df["p2_name"] = p2.name
    return df


def response_curves_for_top_drivers(
    manifest: HazardParameterManifest,
    sensitivities: pd.DataFrame,
    runner: HazardRunner,
    met: pd.DataFrame,
    support: pd.DataFrame,
    *,
    top_k: int = 3,
    n_points: int = 11,
) -> dict[str, pd.DataFrame]:
    """Compute response curves for the top-``k`` drivers ranked by |elasticity|."""
    if sensitivities.empty:
        return {}
    top = sensitivities.head(top_k)
    by_name = {p.name: p for p in manifest.parameters}
    out: dict[str, pd.DataFrame] = {}
    for _, row in top.iterrows():
        spec = by_name.get(row["parameter"])
        if spec is None:
            continue
        try:
            out[spec.name] = response_curve(
                spec, runner, manifest.output_col, met, support, n_points=n_points,
            )
        except KeyError as exc:
            logger.warning("response_curve %s skipped (%s)", spec.name, exc)
    return out
