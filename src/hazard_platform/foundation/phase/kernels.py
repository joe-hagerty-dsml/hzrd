"""Pure-numpy kernels for Precipitation Phase Partitioning."""

from __future__ import annotations

import numpy as np


def liquid_fraction(t_mean: np.ndarray, t_phase: float, a: float) -> np.ndarray:
    """f_liq = logistic(a * (T_mean - T_phase))."""
    raise NotImplementedError


def snow_fraction(f_liq: np.ndarray) -> np.ndarray:
    """f_snow = 1 - f_liq."""
    raise NotImplementedError


def near_freezing_band(t_mean: np.ndarray, half_width: float) -> np.ndarray:
    """Support function for T_mean within [-half_width, +half_width] of 0 C."""
    raise NotImplementedError


def freezing_rain_support(
    f_liq: np.ndarray,
    near_surface_freezing: np.ndarray,
    wetness_support: np.ndarray,
) -> np.ndarray:
    """FR = f_liq * near_surface_freezing * wetness_support."""
    raise NotImplementedError


def wet_snow_support(
    f_snow: np.ndarray,
    near_freezing: np.ndarray,
    high_humidity_support: np.ndarray,
) -> np.ndarray:
    """WS = f_snow * near_freezing_band * high_humidity_support."""
    raise NotImplementedError


def rain_on_snow_support(
    f_liq: np.ndarray,
    antecedent_snow_state: np.ndarray,
) -> np.ndarray:
    """ROS = f_liq * antecedent_snow_state."""
    raise NotImplementedError


def near_freezing_precipitation(
    precip: np.ndarray,
    near_freezing: np.ndarray,
) -> np.ndarray:
    """P_nf = P * near_freezing_band."""
    raise NotImplementedError
