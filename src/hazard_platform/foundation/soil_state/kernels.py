"""Pure-numpy kernels for the Soil Physical State engine.

Math from the master spec:

- DL(x)             = f(drainage_class, permeability, restrictive_depth)
- FS(x)             = f(silt_fraction, clay_fraction)  [static susceptibility]
- SS(x)             = f(clay_fraction)                  [static susceptibility]
- MCA_k(x,t)        = max(Sat over k) - min(Sat over k)
- FZ(x,t)           = sigmoid(-slope * T_soil) * sat_factor
- FI(x,t)           = sigmoid(b1*Sat + b2*DL + b3*SS + b4*FS + b5*GW + intercept)
- UME(x,t)          = f(saturation, gw_proxy, ponding, DL)

Static kernels accept whatever vectorisation the caller passes;
daily/dynamic kernels expect 1-D arrays in time order.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.temporal import rolling


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def storage_capacity(awc_mm: np.ndarray) -> np.ndarray:
    """Pass-through of AWC; lifted as a kernel for symmetry."""
    return np.maximum(np.asarray(awc_mm, dtype=np.float64), 0.0)


def drainage_limitation(
    drainage_class: np.ndarray,
    *,
    permeability_mm_h: np.ndarray,
    restrictive_depth_cm: np.ndarray,
    drainage_class_to_limitation: dict[str, float],
    drainage_limitation_default: float,
    permeability_scale_mm_h: float,
    restrictive_depth_scale_cm: float,
    permeability_weight: float,
    restrictive_weight: float,
) -> np.ndarray:
    """Drainage limitation in ``[0, 1]`` (1 = very poorly drained).

    Combines drainage-class baseline with normalized permeability (lower
    -> higher limitation) and restrictive-depth (shallower -> higher).
    """
    arr = np.asarray(drainage_class)
    base = np.full(arr.shape, drainage_limitation_default, dtype=np.float64)
    for k, v in drainage_class_to_limitation.items():
        base[arr == k] = v
    perm_n = np.clip(
        1.0 - np.asarray(permeability_mm_h, dtype=np.float64) / permeability_scale_mm_h,
        0.0, 1.0,
    )
    rest_n = np.clip(
        1.0 - np.asarray(restrictive_depth_cm, dtype=np.float64) / restrictive_depth_scale_cm,
        0.0, 1.0,
    )
    base_weight = max(0.0, 1.0 - permeability_weight - restrictive_weight)
    return np.clip(
        base_weight * base + permeability_weight * perm_n + restrictive_weight * rest_n,
        0.0, 1.0,
    )


def restrictive_layer_support(
    restrictive_depth_cm: np.ndarray, *, depth_scale_cm: float,
) -> np.ndarray:
    """Restrictive-layer support in ``[0, 1]``.

    Shallower restrictive layer -> higher support (closer to 1).
    """
    if depth_scale_cm <= 0:
        raise ValueError("depth_scale_cm must be positive")
    d = np.maximum(np.asarray(restrictive_depth_cm, dtype=np.float64), 0.0)
    return np.clip(1.0 - d / depth_scale_cm, 0.0, 1.0)


def shrink_swell_susceptibility(
    clay_fraction: np.ndarray,
    *,
    clay_threshold: float,
    clay_scale: float,
) -> np.ndarray:
    """Shrink-swell static susceptibility in ``[0, 1]``.

    Below ``clay_threshold`` clay fraction, susceptibility is ~0; rises
    linearly with clay above the threshold.
    """
    if clay_scale <= 0:
        raise ValueError("clay_scale must be positive")
    c = np.clip(np.asarray(clay_fraction, dtype=np.float64), 0.0, 1.0)
    excess = np.maximum(c - clay_threshold, 0.0)
    return np.clip(excess / clay_scale, 0.0, 1.0)


def frost_susceptibility(
    *,
    silt_fraction: np.ndarray,
    clay_fraction: np.ndarray,
    silt_weight: float,
    clay_weight: float,
) -> np.ndarray:
    """Frost-susceptibility static index in ``[0, 1]``.

    Silt is the dominant ice-lensing risk per Casagrande / Beskow; clay
    contributes less because of low permeability.
    """
    s = np.clip(np.asarray(silt_fraction, dtype=np.float64), 0.0, 1.0)
    c = np.clip(np.asarray(clay_fraction, dtype=np.float64), 0.0, 1.0)
    return np.clip(silt_weight * s + clay_weight * c, 0.0, 1.0)


def frozen_state_support(
    *,
    soil_temp_c: np.ndarray,
    saturation: np.ndarray,
    temp_slope: float,
) -> np.ndarray:
    """Frozen-state support in ``[0, 1]``.

    ``FZ = sigmoid(-temp_slope * T_soil) * saturation``.
    """
    if temp_slope <= 0:
        raise ValueError("temp_slope must be positive")
    t = np.asarray(soil_temp_c, dtype=np.float64)
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    return np.clip(_sigmoid(-temp_slope * t) * sat, 0.0, 1.0)


def moisture_cycle_amplitude(saturation: np.ndarray, *, window: int) -> np.ndarray:
    """Trailing rolling ``max - min`` of saturation over ``window`` samples.

    First ``window-1`` outputs are NaN (insufficient history).
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    arr = np.asarray(saturation, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    # Window over the time (last) axis, and short-circuit on that axis
    # rather than on total size: a (n_cells, n_steps) panel can hold more
    # elements than the window while each series is still too short.
    if arr.shape[-1] < window:
        return out
    view = np.lib.stride_tricks.sliding_window_view(arr, window, axis=-1)
    out[..., window - 1:] = np.nanmax(view, axis=-1) - np.nanmin(view, axis=-1)
    return out


def moisture_cycle_amplitude_partial(
    saturation: np.ndarray, *, window: int,
) -> np.ndarray:
    """:func:`moisture_cycle_amplitude` over PARTIAL windows during spin-up.

    Identical from ``t >= window`` onward. Before that it is the range of
    however much record exists - 0 at the very first sample, which is the
    honest answer since no swing can have been observed yet - rather than
    NaN. Use this when the amplitude feeds a composite score: NaN there
    reads as "no amplitude" and steps the score when the window fills.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    return rolling.rolling_range_partial(saturation, window)


def foundation_instability_support(
    *,
    saturation: np.ndarray,
    drainage_limitation_arr: np.ndarray,
    shrink_swell_arr: np.ndarray,
    frost_susceptibility_arr: np.ndarray,
    groundwater_arr: np.ndarray,
    weight_saturation: float,
    weight_drainage: float,
    weight_shrink_swell: float,
    weight_frost: float,
    weight_groundwater: float,
    intercept: float,
) -> np.ndarray:
    """Foundation instability support in ``[0, 1]``.

    Sigmoid combination of normalized saturation, drainage limitation,
    shrink-swell susceptibility, frost susceptibility, and shallow
    groundwater proxy. All inputs must be in ``[0, 1]``.
    """
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    dl = np.clip(np.asarray(drainage_limitation_arr, dtype=np.float64), 0.0, 1.0)
    ss = np.clip(np.asarray(shrink_swell_arr, dtype=np.float64), 0.0, 1.0)
    fs = np.clip(np.asarray(frost_susceptibility_arr, dtype=np.float64), 0.0, 1.0)
    gw = np.clip(np.asarray(groundwater_arr, dtype=np.float64), 0.0, 1.0)
    z = (
        weight_saturation * sat
        + weight_drainage * dl
        + weight_shrink_swell * ss
        + weight_frost * fs
        + weight_groundwater * gw
        + intercept
    )
    return _sigmoid(z)


def underground_moisture_exposure(
    *,
    saturation: np.ndarray,
    gw_proxy: np.ndarray,
    ponding_mm: np.ndarray,
    drainage_limitation_arr: np.ndarray,
) -> np.ndarray:
    """Underground moisture exposure in ``[0, 1]``.

    Mean of normalized inputs (saturation, gw, ponding<=>logistic, DL),
    capturing how exposed below-ground assets are to moisture.
    """
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    gw = np.clip(np.asarray(gw_proxy, dtype=np.float64), 0.0, 1.0)
    pond_n = _sigmoid(np.asarray(ponding_mm, dtype=np.float64) / 5.0 - 1.0)
    dl = np.clip(np.asarray(drainage_limitation_arr, dtype=np.float64), 0.0, 1.0)
    return np.clip(0.30 * sat + 0.30 * gw + 0.20 * pond_n + 0.20 * dl, 0.0, 1.0)
