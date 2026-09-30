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
from hazard_platform.sensitivity.analytical import (
    ANALYTICAL_MODELS,
    EXACT_MODELS,
    EXACT_MODELS_BY_HAZARD,
    AnalyticalModel,
    analytical_table,
    exact_models_for,
)
from hazard_platform.sensitivity.drivers import (
    KeyDriverAnalysis,
    KeyDriverConfig,
    build_cross_hazard_matrix,
)
from hazard_platform.sensitivity.extremes import (
    GPDFit,
    fit_gpd,
    peaks_over_threshold,
    return_level_curve,
    return_levels,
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
from hazard_platform.sensitivity.sobol import (
    SobolConfig,
    sobol_indices,
)
from hazard_platform.sensitivity.spatiotemporal import (
    conditional_elasticity_by_regime,
    lag_autocorrelation,
    monthly_elasticity_matrix,
    per_cell_pearson_sensitivity,
    spatiotemporal_variance_decomposition,
)
from hazard_platform.sensitivity.structural import (
    StructuralConfig,
    StructuralVariant,
    run_structural_ensemble,
    summarize_ensemble,
    variants_for,
)
from hazard_platform.sensitivity.uq import (
    UQConfig,
    monte_carlo,
    summarize,
    variance_shares,
)

__all__ = [
    "ALL_MANIFESTS",
    "ANALYTICAL_MODELS",
    "EXACT_MODELS",
    "EXACT_MODELS_BY_HAZARD",
    "AnalyticalModel",
    "HazardParameterManifest",
    "KeyDriverAnalysis",
    "KeyDriverConfig",
    "ParameterSpec",
    "SobolConfig",
    "StructuralConfig",
    "StructuralVariant",
    "UQConfig",
    "analytical_table",
    "exact_models_for",
    "build_cross_hazard_matrix",
    "monte_carlo",
    "response_curve",
    "response_curves_for_top_drivers",
    "response_surface",
    "run_structural_ensemble",
    "sobol_indices",
    "summarize",
    "summarize_ensemble",
    "variance_shares",
    "variants_for",
    "viz",
    # Spatio-temporal + extremes (§7)
    "GPDFit",
    "conditional_elasticity_by_regime",
    "fit_gpd",
    "lag_autocorrelation",
    "monthly_elasticity_matrix",
    "peaks_over_threshold",
    "per_cell_pearson_sensitivity",
    "return_level_curve",
    "return_levels",
    "spatiotemporal_variance_decomposition",
]
