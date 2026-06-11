"""Finite-difference Key-Driver analysis for a hazard pipeline.

Computes partial derivatives ∂H/∂x of the hazard output H with respect to
every parameter x in the hazard's :class:`HazardParameterManifest`, via a
central finite difference around the parameter baseline. Three quantities
land in the result:

- ``dH_dx``        — raw partial derivative (units: ``H_units`` / ``x_units``)
- ``elasticity``   — dimensionless ``(x_0 / H_0) · ∂H/∂x``; the natural ranking
                     metric for tornado plots ("a 1 % change in x moves H by
                     this many %")
- ``share_pct``    — each parameter's share of the total absolute elasticity,
                     giving an at-a-glance "% of the hazard driven by this
                     parameter" view

The whole pipeline runs end-to-end through the foundation engines, so the
sensitivities capture the full *input → foundation → hazard* chain, which is
how the dashboard tells the user "the wind hazard is X % driven by gust
speed and Y % by surface roughness through the foundation.terrain pathway".
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hazard_platform.sensitivity.parameters import (
    HazardParameterManifest,
    ParameterSpec,
)

logger = logging.getLogger(__name__)


HazardRunner = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


def _aggregate(gold: pd.DataFrame, col: str) -> float:
    """Aggregate one hazard run to a single scalar (cell-day mean)."""
    if col not in gold.columns:
        raise KeyError(f"hazard output column {col!r} missing from gold")
    return float(np.nanmean(gold[col].to_numpy(dtype=np.float64)))


def _perturb_column(df: pd.DataFrame, col: str, delta: float) -> pd.DataFrame:
    """Return a copy of ``df`` with ``df[col]`` shifted by ``delta`` (additive)."""
    if col not in df.columns:
        raise KeyError(f"column {col!r} not on input frame; columns={list(df.columns)}")
    out = df.copy()
    out[col] = out[col].astype(float) + float(delta)
    return out


@dataclass
class KeyDriverConfig:
    """Configuration for the central-difference driver analysis."""

    #: Fraction of baseline used as the central-difference step (5 % default).
    perturbation_frac: float = 0.05
    #: Minimum absolute step size, used when ``baseline`` is close to zero.
    min_abs_step: float = 1e-3


class KeyDriverAnalysis:
    """Driver-by-driver finite-difference sensitivities for one hazard."""

    def __init__(
        self,
        manifest: HazardParameterManifest,
        runner: HazardRunner,
        config: KeyDriverConfig | None = None,
    ) -> None:
        self.manifest = manifest
        self.runner = runner
        self.config = config or KeyDriverConfig()

    # ------------------------------------------------------------------ run

    def run(
        self, met: pd.DataFrame, support: pd.DataFrame,
    ) -> tuple[pd.DataFrame, float]:
        """Return ``(sensitivity_df, baseline_H)`` for the manifest's params."""
        baseline = self.runner(met, support)
        H0 = _aggregate(baseline, self.manifest.output_col)
        logger.info(
            "%s baseline H=%g (cell-day mean of %s)",
            self.manifest.hazard_key, H0, self.manifest.output_col,
        )

        rows = []
        for param in self.manifest.parameters:
            try:
                row = self._one_param(param, met, support, H0)
            except KeyError as exc:
                logger.warning("%s: skip %s (%s)", self.manifest.hazard_key, param.name, exc)
                continue
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            total = float(df["elasticity"].abs().sum())
            df["share_pct"] = (df["elasticity"].abs() / total * 100.0) if total else 0.0
            df = df.sort_values("elasticity", key=lambda s: s.abs(), ascending=False)
            df = df.reset_index(drop=True)
        return df, H0

    # ------------------------------------------------------------------ one param

    def _one_param(
        self,
        param: ParameterSpec,
        met: pd.DataFrame,
        support: pd.DataFrame,
        H0: float,
    ) -> dict:
        step = max(
            abs(param.baseline) * self.config.perturbation_frac,
            self.config.min_abs_step,
        )
        met_high, sup_high = self._with_perturbation(param, met, support, +step)
        met_low,  sup_low  = self._with_perturbation(param, met, support, -step)
        H_high = _aggregate(self.runner(met_high, sup_high), self.manifest.output_col)
        H_low  = _aggregate(self.runner(met_low,  sup_low),  self.manifest.output_col)

        dH_dx = (H_high - H_low) / (2.0 * step)
        elasticity = (param.baseline / H0) * dH_dx if H0 else float("nan")
        return {
            "parameter": param.name,
            "source": param.source,
            "units": param.units,
            "description": param.description,
            "baseline": param.baseline,
            "step": step,
            "H_low": H_low,
            "H_high": H_high,
            "dH_dx": dH_dx,
            "elasticity": elasticity,
        }

    def _with_perturbation(
        self, param: ParameterSpec, met: pd.DataFrame, support: pd.DataFrame, delta: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if param.source == "met":
            return _perturb_column(met, param.name, delta), support
        if param.source in ("support", "chem"):
            return met, _perturb_column(support, param.name, delta)
        raise ValueError(f"unknown parameter source {param.source!r}")


def build_cross_hazard_matrix(
    per_hazard: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Tidy cross-hazard sensitivity table for the heatmap.

    Returns a long frame: ``hazard, parameter, elasticity, share_pct, source``
    suitable for ``plotly.express`` heatmaps / ``imshow``.
    """
    rows = []
    for hazard, df in per_hazard.items():
        if df.empty:
            continue
        for _, r in df.iterrows():
            rows.append(
                {
                    "hazard": hazard,
                    "parameter": r["parameter"],
                    "source": r["source"],
                    "elasticity": float(r["elasticity"]),
                    "share_pct": float(r["share_pct"]),
                }
            )
    return pd.DataFrame(rows)
