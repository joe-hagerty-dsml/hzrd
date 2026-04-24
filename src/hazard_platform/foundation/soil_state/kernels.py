"""Pure-numpy kernels for the Soil Physical State engine."""

from __future__ import annotations

import numpy as np


def drainage_limitation(
    drainage_class: np.ndarray,
    permeability: np.ndarray,
    restrictive_depth: np.ndarray,
) -> np.ndarray:
    """DL = f(drainage_class, permeability, restrictive_depth) in [0, 1]."""
    raise NotImplementedError


def frost_susceptibility(
    texture: np.ndarray,
    saturation: np.ndarray,
    freeze_thaw_support: np.ndarray,
) -> np.ndarray:
    """FS in [0, 1]."""
    raise NotImplementedError


def shrink_swell_support(
    clay_fraction: np.ndarray,
    moisture_cycle_amplitude: np.ndarray,
) -> np.ndarray:
    """SS in [0, 1]."""
    raise NotImplementedError


def frozen_state_support(
    t_surface_or_soil: np.ndarray,
    saturation: np.ndarray,
    duration_below_freezing: np.ndarray,
) -> np.ndarray:
    """FZ in [0, 1]."""
    raise NotImplementedError


def foundation_instability_support(
    saturation: np.ndarray,
    drainage_limit: np.ndarray,
    shrink_swell: np.ndarray,
    frost_susceptibility_arr: np.ndarray,
) -> np.ndarray:
    """FI = f(Sat, DL, SS, FS) in [0, 1]."""
    raise NotImplementedError


def underground_moisture_exposure(
    saturation: np.ndarray,
    gw_proxy: np.ndarray,
    ponding: np.ndarray,
    drainage_limit: np.ndarray,
) -> np.ndarray:
    """UME = f(Sat, GW, ponding, DL) in [0, 1]."""
    raise NotImplementedError
