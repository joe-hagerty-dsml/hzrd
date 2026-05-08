"""Confidence-weighted observation blending (master spec Level 1F).

When variance is unavailable, the spec falls back to a simple
confidence-weighted blend:

    x_a = w_obs * y + (1 - w_obs) * x_f
    w_obs = obs_confidence / (obs_confidence + model_confidence)
"""

from __future__ import annotations

import numpy as np


def _weights(obs_confidence: np.ndarray, model_confidence: np.ndarray) -> np.ndarray:
    oc = np.asarray(obs_confidence, dtype=np.float64)
    mc = np.asarray(model_confidence, dtype=np.float64)
    denom = oc + mc
    out = np.zeros(oc.shape, dtype=np.float64)
    pos = denom > 0
    out[pos] = oc[pos] / denom[pos]
    return out


def confidence_weighted_blend(
    x_f: np.ndarray,
    y: np.ndarray,
    *,
    obs_confidence: np.ndarray,
    model_confidence: np.ndarray,
) -> np.ndarray:
    """Return ``w_obs * y + (1 - w_obs) * x_f`` for valid observations.

    Where the observation is NaN or both confidences are zero, the
    forecast state ``x_f`` is returned unchanged.
    """
    xf = np.asarray(x_f, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if xf.shape != yy.shape:
        raise ValueError(f"x_f shape {xf.shape} != y shape {yy.shape}")
    w = _weights(obs_confidence, model_confidence)
    out = xf.copy()
    use = ~np.isnan(yy) & (w > 0)
    out[use] = w[use] * yy[use] + (1.0 - w[use]) * xf[use]
    return out
