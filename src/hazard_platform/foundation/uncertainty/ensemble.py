"""Ensemble aggregation (pure numpy).

All functions operate on a 2-D array of shape ``(n_members, n_obs)`` so a
single column corresponds to one observation across the ensemble. NaN
members are treated as missing and dropped per column.
"""

from __future__ import annotations

import numpy as np


def _validate_2d(members: np.ndarray) -> np.ndarray:
    arr = np.asarray(members, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("members must be a 2-D (n_members, n_obs) array")
    return arr


def ensemble_mean(members: np.ndarray) -> np.ndarray:
    """Per-observation ensemble mean (NaN members dropped)."""
    arr = _validate_2d(members)
    return np.nanmean(arr, axis=0)


def ensemble_spread(members: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Per-observation ensemble standard deviation (NaN members dropped).

    Returns NaN for columns with fewer than ``ddof + 1`` valid members.
    """
    arr = _validate_2d(members)
    valid = np.sum(~np.isnan(arr), axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    sufficient = valid > ddof
    if np.any(sufficient):
        out[sufficient] = np.nanstd(arr[:, sufficient], axis=0, ddof=ddof)
    return out


def ensemble_quantiles(members: np.ndarray, quantiles: list[float]) -> np.ndarray:
    """Per-observation ensemble quantiles.

    Args:
        members: ``(n_members, n_obs)`` array.
        quantiles: List of quantiles in ``[0, 1]``.

    Returns:
        Array of shape ``(len(quantiles), n_obs)``.
    """
    arr = _validate_2d(members)
    qs = np.asarray(quantiles, dtype=np.float64)
    if np.any((qs < 0) | (qs > 1)):
        raise ValueError("quantiles must be in [0, 1]")
    return np.nanquantile(arr, qs, axis=0)


def ensemble_exceedance_probability(
    members: np.ndarray, threshold: float,
) -> np.ndarray:
    """``P(H > h*) = (1/M) * sum_m 1[H_m > h*]`` per observation.

    NaN members are dropped from both numerator and denominator. Returns
    NaN for columns with no valid members.
    """
    arr = _validate_2d(members)
    n_obs = arr.shape[1]
    valid = np.sum(~np.isnan(arr), axis=0)
    out = np.full(n_obs, np.nan, dtype=np.float64)
    has_data = valid > 0
    if np.any(has_data):
        exceed = (arr > threshold) & ~np.isnan(arr)
        out[has_data] = np.sum(exceed, axis=0)[has_data] / valid[has_data]
    return out
