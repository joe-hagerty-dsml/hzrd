"""Pure-numpy kernels for the Land-Surface Energy Balance engine."""

from __future__ import annotations

import numpy as np


def mean_temperature(t_min: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    """T_mean = 0.5 * (T_min + T_max)."""
    raise NotImplementedError


def diurnal_range(t_min: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    """DeltaT = T_max - T_min."""
    raise NotImplementedError


def net_radiation_proxy(
    radiation: np.ndarray,
    albedo: np.ndarray,
    cloud_or_humidity_proxy: np.ndarray,
) -> np.ndarray:
    """R_net proxy from incoming radiation, albedo, and cloud/humidity support."""
    raise NotImplementedError


def surface_temperature_proxy(
    t_mean: np.ndarray,
    radiation_norm: np.ndarray,
    solar_exposure: np.ndarray,
    wind: np.ndarray,
    wetness: np.ndarray,
    a1: float,
    a2: float,
    a3: float,
    a4: float,
) -> np.ndarray:
    """T_surface = T_mean + a1*Rad_norm + a2*solar_exp - a3*wind_cooling - a4*wetness_cooling."""
    raise NotImplementedError


def drying_energy(
    radiation: np.ndarray,
    vpd: np.ndarray,
    t_surface: np.ndarray,
    wind: np.ndarray,
) -> np.ndarray:
    """E_dry support in [0, 1]."""
    raise NotImplementedError


def melt_thaw_support(
    t_surface: np.ndarray,
    radiation: np.ndarray,
    warming_rate: np.ndarray,
) -> np.ndarray:
    """M_thaw = f(T_surface > 0, Rad, warming_rate)."""
    raise NotImplementedError


def reference_et(
    t_mean: np.ndarray,
    radiation: np.ndarray,
    vpd_or_rh: np.ndarray,
    wind: np.ndarray,
    method: str,
) -> np.ndarray:
    """ET0 (mm/day) via the configured method."""
    raise NotImplementedError


def freeze_thaw_transition_energy(
    t_surface: np.ndarray,
    radiation: np.ndarray,
) -> np.ndarray:
    """Energy available for freeze-thaw transitions at the surface."""
    raise NotImplementedError
