"""Pure-numpy kernels for Hydrologic State."""

from __future__ import annotations

import numpy as np


def effective_precipitation(precip: np.ndarray, runoff: np.ndarray) -> np.ndarray:
    """P_eff = P - R."""
    raise NotImplementedError


def surface_runoff(
    precip: np.ndarray,
    i_cap: np.ndarray,
    slope: np.ndarray,
    saturation: np.ndarray,
) -> np.ndarray:
    """R = max(0, P - I_cap) adjusted by slope and saturation."""
    raise NotImplementedError


def actual_infiltration(p_eff: np.ndarray, i_cap: np.ndarray) -> np.ndarray:
    """I = min(P_eff, I_cap)."""
    raise NotImplementedError


def drainage(storage: np.ndarray, k_drain: np.ndarray) -> np.ndarray:
    """Drain = k_drain * S, clipped to [0, S]."""
    raise NotImplementedError


def update_soil_storage(
    storage_prev: np.ndarray,
    infiltration: np.ndarray,
    et0: np.ndarray,
    drain: np.ndarray,
    lateral_net: np.ndarray,
) -> np.ndarray:
    """S(t+1) = S(t) + I - ET0 - Drain + L_net."""
    raise NotImplementedError


def soil_saturation(storage: np.ndarray, awc: np.ndarray) -> np.ndarray:
    """Sat = S / AWC, clipped to [0, 1] unless oversaturation modeled."""
    raise NotImplementedError


def lateral_net_flow(
    storage: np.ndarray,
    neighbor_storage: np.ndarray,
    weights: np.ndarray,
    eta: float,
) -> np.ndarray:
    """L_net = eta * sum_j w_ij * (S_j - S_x), bounded."""
    raise NotImplementedError


def flow_concentration(runoff: np.ndarray, flow_accum: np.ndarray) -> np.ndarray:
    """Flow = R * FlowAccum."""
    raise NotImplementedError


def ponding(flow: np.ndarray, slope: np.ndarray, drainage_arr: np.ndarray) -> np.ndarray:
    """Pond = f(Flow, slope, drainage)."""
    raise NotImplementedError


def shallow_groundwater_proxy(
    saturation: np.ndarray,
    drainage_arr: np.ndarray,
    wetness_persistence: np.ndarray,
    restrictive_depth: np.ndarray,
) -> np.ndarray:
    """GW = f(Sat, drainage, wetness_persistence, restrictive_depth)."""
    raise NotImplementedError


def wetness_persistence(saturation: np.ndarray, window: int) -> np.ndarray:
    """W_p,k = rolling_mean(Sat, k)."""
    raise NotImplementedError


def antecedent_precipitation_index(precip: np.ndarray, window: int) -> np.ndarray:
    """API over trailing ``window`` days."""
    raise NotImplementedError


def climatic_water_deficit(et0: np.ndarray, p_eff: np.ndarray) -> np.ndarray:
    """CWD = max(0, ET0 - P_eff)."""
    raise NotImplementedError
