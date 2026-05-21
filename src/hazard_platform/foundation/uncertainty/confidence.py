"""Confidence scoring (master spec Level 1E)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceWeights:
    """Weights for the confidence-score linear combination.

    Positive contributions: source quality, spatial coverage, temporal
    coverage, observation density, model calibration. Negative
    contributions: interpolation penalty, ensemble spread penalty.
    """

    source_quality: float = 0.20
    spatial_coverage: float = 0.15
    temporal_coverage: float = 0.15
    observation_density: float = 0.15
    model_calibration: float = 0.20
    interpolation_penalty: float = 0.10
    ensemble_spread_penalty: float = 0.05


DEFAULT_CONFIDENCE_WEIGHTS = ConfidenceWeights()


def confidence_score(
    *,
    source_quality: np.ndarray,
    spatial_coverage: np.ndarray,
    temporal_coverage: np.ndarray,
    observation_density: np.ndarray,
    model_calibration: np.ndarray,
    interpolation_penalty: np.ndarray,
    ensemble_spread_penalty: np.ndarray,
    weights: ConfidenceWeights = DEFAULT_CONFIDENCE_WEIGHTS,
) -> np.ndarray:
    """Compute the master-spec confidence score in ``[0, 1]``.

    All inputs are arrays in ``[0, 1]``. The function clips the linear
    combination to ``[0, 1]`` and does not renormalize the weights.
    """
    arrays = {
        "source_quality": np.asarray(source_quality, dtype=np.float64),
        "spatial_coverage": np.asarray(spatial_coverage, dtype=np.float64),
        "temporal_coverage": np.asarray(temporal_coverage, dtype=np.float64),
        "observation_density": np.asarray(observation_density, dtype=np.float64),
        "model_calibration": np.asarray(model_calibration, dtype=np.float64),
        "interpolation_penalty": np.asarray(interpolation_penalty, dtype=np.float64),
        "ensemble_spread_penalty": np.asarray(
            ensemble_spread_penalty, dtype=np.float64
        ),
    }
    shape = arrays["source_quality"].shape
    for name, arr in arrays.items():
        if arr.shape != shape:
            raise ValueError(
                f"{name} shape {arr.shape} does not match {shape}"
            )

    score = (
        weights.source_quality * arrays["source_quality"]
        + weights.spatial_coverage * arrays["spatial_coverage"]
        + weights.temporal_coverage * arrays["temporal_coverage"]
        + weights.observation_density * arrays["observation_density"]
        + weights.model_calibration * arrays["model_calibration"]
        - weights.interpolation_penalty * arrays["interpolation_penalty"]
        - weights.ensemble_spread_penalty * arrays["ensemble_spread_penalty"]
    )
    return np.clip(score, 0.0, 1.0)


def default_hazard_confidence(
    coverage_flag: np.ndarray,
    *,
    source_quality: float = 0.85,
    spatial_coverage: float = 1.0,
    observation_density: float = 1.0,
    model_calibration: float = 0.50,
    interpolation_penalty: float = 0.0,
    ensemble_spread: np.ndarray | float = 0.0,
    weights: ConfidenceWeights = DEFAULT_CONFIDENCE_WEIGHTS,
) -> np.ndarray:
    """Composite confidence score for a deterministic hazard pipeline.

    Wraps :func:`confidence_score` with sensible defaults for the
    single-cell-per-time-series hazard pipelines:

    - ``temporal_coverage`` comes from the per-row ``coverage_flag``
      (boolean or 0/1 numeric).
    - ``spatial_coverage`` defaults to 1.0 (single cell fully covered).
    - ``observation_density`` defaults to 1.0 (daily timestep).
    - ``source_quality`` and ``model_calibration`` are scalar tunables
      that callers can override from hazard config.
    - ``interpolation_penalty`` defaults to 0 (raw data, no
      interpolation).
    - ``ensemble_spread`` is a per-row array (or scalar) clipped to
      ``[0, 1]``; it feeds the ``ensemble_spread_penalty`` weight.

    All scalar inputs are broadcast to the shape of ``coverage_flag``.
    """
    cov = np.asarray(coverage_flag, dtype=np.float64)
    n = cov.shape
    spread = np.broadcast_to(
        np.clip(np.asarray(ensemble_spread, dtype=np.float64), 0.0, 1.0), n,
    )
    return confidence_score(
        source_quality=np.full(n, np.clip(source_quality, 0.0, 1.0)),
        spatial_coverage=np.full(n, np.clip(spatial_coverage, 0.0, 1.0)),
        temporal_coverage=np.clip(cov, 0.0, 1.0),
        observation_density=np.full(n, np.clip(observation_density, 0.0, 1.0)),
        model_calibration=np.full(n, np.clip(model_calibration, 0.0, 1.0)),
        interpolation_penalty=np.full(n, np.clip(interpolation_penalty, 0.0, 1.0)),
        ensemble_spread_penalty=spread,
        weights=weights,
    )
