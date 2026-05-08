"""Scalar Kalman-like update (master spec Level 1F).

Implements the analytic gain ``K = sigma_f^2 / (sigma_f^2 + sigma_obs^2)``
and the analyzed state ``x_a = x_f + K * (y - x_f)`` for scalar /
diagonal-uncertainty cases. Identity observation operator is assumed —
i.e. observations and forecast state are in the same units. Engines that
need a non-identity ``H`` should pre-transform ``y`` before calling.
"""

from __future__ import annotations

import numpy as np


def kalman_gain(sigma_f: np.ndarray, sigma_obs: np.ndarray) -> np.ndarray:
    """Return ``K = sigma_f^2 / (sigma_f^2 + sigma_obs^2)``.

    NaN inputs propagate. Negative variances raise ``ValueError``.
    """
    sf = np.asarray(sigma_f, dtype=np.float64)
    so = np.asarray(sigma_obs, dtype=np.float64)
    finite = ~(np.isnan(sf) | np.isnan(so))
    if np.any(finite & ((sf < 0) | (so < 0))):
        raise ValueError("standard deviations must be non-negative")
    denom = sf ** 2 + so ** 2
    out = np.full(sf.shape, np.nan, dtype=np.float64)
    nonzero = finite & (denom > 0)
    out[nonzero] = (sf[nonzero] ** 2) / denom[nonzero]
    return out


def kalman_update(
    x_f: np.ndarray,
    y: np.ndarray,
    *,
    sigma_f: np.ndarray,
    sigma_obs: np.ndarray,
) -> np.ndarray:
    """Return analyzed state ``x_a = x_f + K * (y - x_f)``.

    Args:
        x_f: Background / forecast state (same length as ``y``).
        y: Observation series (NaN means no observation -> falls back to ``x_f``).
        sigma_f: Forecast standard deviation.
        sigma_obs: Observation standard deviation.
    """
    xf = np.asarray(x_f, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if xf.shape != yy.shape:
        raise ValueError(f"x_f shape {xf.shape} != y shape {yy.shape}")
    K = kalman_gain(sigma_f, sigma_obs)
    out = xf.copy()
    have_obs = ~np.isnan(yy) & ~np.isnan(K)
    out[have_obs] = xf[have_obs] + K[have_obs] * (yy[have_obs] - xf[have_obs])
    return out
