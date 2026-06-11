"""Key-Driver sensitivity + UQ analysis for the hazard models.

Top-level surface:

- :class:`ParameterSpec`, :class:`HazardParameterManifest`, :data:`ALL_MANIFESTS`
  — the bridge between foundation engine outputs / raw inputs and the
  hazard pipelines.
- :class:`KeyDriverAnalysis` — finite-difference partial derivatives
  ∂H/∂x + elasticities.
- :func:`response_curve` / :func:`response_surface` /
  :func:`response_curves_for_top_drivers` — 1D sweeps + 2D contours.
- :func:`monte_carlo`, :func:`summarize`, :func:`variance_shares` — the
  parametric UQ harness.
- :mod:`hazard_platform.sensitivity.viz` — Plotly tornado, response
  curves, response surfaces, UQ violin, variance donut, cross-hazard heatmap.
"""

from __future__ import annotations

from hazard_platform.sensitivity import viz
from hazard_platform.sensitivity.drivers import (
    KeyDriverAnalysis,
    KeyDriverConfig,
    build_cross_hazard_matrix,
)
from hazard_platform.sensitivity.parameters import (
    ALL_MANIFESTS,
    HazardParameterManifest,
    ParameterSpec,
)
from hazard_platform.sensitivity.response import (
    response_curve,
    response_curves_for_top_drivers,
    response_surface,
)
from hazard_platform.sensitivity.uq import (
    UQConfig,
    monte_carlo,
    summarize,
    variance_shares,
)

__all__ = [
    "ALL_MANIFESTS",
    "HazardParameterManifest",
    "KeyDriverAnalysis",
    "KeyDriverConfig",
    "ParameterSpec",
    "UQConfig",
    "build_cross_hazard_matrix",
    "monte_carlo",
    "response_curve",
    "response_curves_for_top_drivers",
    "response_surface",
    "summarize",
    "variance_shares",
    "viz",
]
