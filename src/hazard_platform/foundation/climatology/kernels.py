"""Pure-numpy kernels for Climatology / Anomaly / Event."""

from __future__ import annotations

import numpy as np


def monthly_climatology(values: np.ndarray, months: np.ndarray) -> np.ndarray:
    """mu_m(x) = mean(X | month = m), returned as a length-12 array."""
    raise NotImplementedError


def seasonal_climatology(values: np.ndarray, seasons: np.ndarray) -> np.ndarray:
    """mu_s(x) = mean(X | season = s)."""
    raise NotImplementedError


def anomaly(values: np.ndarray, climatology: np.ndarray) -> np.ndarray:
    """A(x,t) = X(x,t) - mu_m(x)."""
    raise NotImplementedError


def z_anomaly(
    values: np.ndarray,
    climatology_mean: np.ndarray,
    climatology_std: np.ndarray,
) -> np.ndarray:
    """Z(x,t) = (X - mu) / sigma with safe handling of sigma -> 0."""
    raise NotImplementedError


def empirical_percentile(values: np.ndarray) -> np.ndarray:
    """rank(X) / N on a per-cell time series."""
    raise NotImplementedError


def threshold_exceedance(values: np.ndarray, threshold: float) -> np.ndarray:
    """Binary indicator I_tau(x,t) = 1[X > tau]."""
    raise NotImplementedError


def event_segments(exceedance: np.ndarray, gap_tolerance: int) -> np.ndarray:
    """Segment exceedance time series into events; return integer event_id array.

    Zero runs shorter than ``gap_tolerance`` are bridged into a single event.
    """
    raise NotImplementedError
