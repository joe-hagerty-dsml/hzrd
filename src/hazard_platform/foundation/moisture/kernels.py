"""Pure-numpy kernels for the Moisture / Wetness Regime engine."""

from __future__ import annotations

import numpy as np


def wetness_indicator(
    rh: np.ndarray,
    precip: np.ndarray,
    rh_threshold: float,
    precip_threshold: float,
) -> np.ndarray:
    """W = 1 if RH >= RH_thr OR P > P_thr else 0."""
    raise NotImplementedError


def time_of_wetness(wetness: np.ndarray, window: int) -> np.ndarray:
    """TOW_k(t) = sum_{i=0}^{k-1} W(t-i)."""
    raise NotImplementedError


def wet_dry_cycle_count(wetness: np.ndarray, window: int) -> np.ndarray:
    """Count transitions in W over the trailing ``window``."""
    raise NotImplementedError


def humidity_persistence(rh_or_w: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean of RH or W over window."""
    raise NotImplementedError


def condensation_favorability(
    rh: np.ndarray,
    t_air_minus_surface: np.ndarray,
    wind: np.ndarray,
    radiation: np.ndarray,
) -> np.ndarray:
    """Condensation favorability in [0, 1]."""
    raise NotImplementedError


def drying_rate_proxy(
    vpd: np.ndarray,
    radiation: np.ndarray,
    wind: np.ndarray,
    t_surface: np.ndarray,
) -> np.ndarray:
    """Proxy drying rate for surface water."""
    raise NotImplementedError
