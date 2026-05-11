"""Pure-numpy kernels for Precipitation Phase Partitioning.

Math from the master spec:

- NF(t)        = exp(-T_mean^2 / (2 * sigma^2))
- f_liq(t)     = 1 / (1 + exp(-a * (T_wetbulb - T_phase)))
- T_wetbulb_p  = Stull (2011) approximation from T_air and RH
- f_snow       = 1 - f_liq
- Mixed        = 1 if T_min < 0 and T_max > 0 and P > P_thr else 0
- FR           = f_liq * surface_freezing_support * wetness_support
- WS           = f_snow * NF * surface_retention
- ROS          = f_liq * antecedent_snow_state
- P_nf         = P * NF
- P_liq        = P * f_liq
- SWE_proxy    = P * f_snow
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def near_freezing_support(t_mean_c: np.ndarray, *, sigma_c: float) -> np.ndarray:
    """``NF(t) = exp(-T_mean^2 / (2 * sigma^2))`` in ``[0, 1]``."""
    if sigma_c <= 0:
        raise ValueError("sigma_c must be positive")
    t = np.asarray(t_mean_c, dtype=np.float64)
    return np.exp(-(t ** 2) / (2.0 * sigma_c ** 2))


def wet_bulb_proxy_stull(t_air_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) wet-bulb temperature proxy from T_air (C) and RH (%).

    Accurate to ~0.3 K for ``RH > 50%`` and ``-20 < T < 50``. Outside
    those ranges this remains a workable proxy.
    """
    t = np.asarray(t_air_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )


def liquid_fraction(
    t_wetbulb_c: np.ndarray, *, t_phase_c: float, slope: float,
) -> np.ndarray:
    """``f_liq = sigmoid(slope * (T_wetbulb - T_phase))`` in ``[0, 1]``."""
    if slope <= 0:
        raise ValueError("slope must be positive")
    t = np.asarray(t_wetbulb_c, dtype=np.float64)
    return _sigmoid(slope * (t - t_phase_c))


def snow_fraction(f_liq: np.ndarray) -> np.ndarray:
    """``f_snow = 1 - f_liq``, clipped into ``[0, 1]``."""
    return np.clip(1.0 - np.asarray(f_liq, dtype=np.float64), 0.0, 1.0)


def mixed_precip_support(
    t_min_c: np.ndarray,
    t_max_c: np.ndarray,
    precip_mm: np.ndarray,
    *,
    precip_threshold_mm: float,
) -> np.ndarray:
    """Binary support: 1 when ``T_min < 0 < T_max`` AND ``P > threshold``."""
    tn = np.asarray(t_min_c, dtype=np.float64)
    tx = np.asarray(t_max_c, dtype=np.float64)
    p = np.asarray(precip_mm, dtype=np.float64)
    return ((tn < 0.0) & (tx > 0.0) & (p > precip_threshold_mm)).astype(np.int64)


def surface_freezing_support(
    t_surface_c: np.ndarray, *, slope: float,
) -> np.ndarray:
    """``S_freeze = sigmoid(-slope * T_surface)``: high when T_surface < 0."""
    if slope <= 0:
        raise ValueError("slope must be positive")
    return _sigmoid(-slope * np.asarray(t_surface_c, dtype=np.float64))


def freezing_rain_support(
    f_liq: np.ndarray,
    surface_freezing: np.ndarray,
    wetness_support: np.ndarray,
) -> np.ndarray:
    """``FR = f_liq * surface_freezing * wetness_support`` in ``[0, 1]``."""
    return np.clip(
        np.asarray(f_liq, dtype=np.float64)
        * np.asarray(surface_freezing, dtype=np.float64)
        * np.asarray(wetness_support, dtype=np.float64),
        0.0, 1.0,
    )


def wet_snow_support(
    f_snow: np.ndarray,
    near_freezing: np.ndarray,
    surface_retention: np.ndarray,
) -> np.ndarray:
    """``WS = f_snow * near_freezing * surface_retention`` in ``[0, 1]``."""
    return np.clip(
        np.asarray(f_snow, dtype=np.float64)
        * np.asarray(near_freezing, dtype=np.float64)
        * np.asarray(surface_retention, dtype=np.float64),
        0.0, 1.0,
    )


def rain_on_snow_support(
    f_liq: np.ndarray, antecedent_snow_state: np.ndarray,
) -> np.ndarray:
    """``ROS = f_liq * antecedent_snow_state`` in ``[0, 1]``.

    ``antecedent_snow_state`` should be a unit-interval indicator of
    snow-on-ground at start of day.
    """
    return np.clip(
        np.asarray(f_liq, dtype=np.float64)
        * np.clip(np.asarray(antecedent_snow_state, dtype=np.float64), 0.0, 1.0),
        0.0, 1.0,
    )


def near_freezing_precipitation(
    precip_mm: np.ndarray, near_freezing: np.ndarray,
) -> np.ndarray:
    """``P_nf = P * NF`` in mm."""
    return np.maximum(
        np.asarray(precip_mm, dtype=np.float64)
        * np.clip(np.asarray(near_freezing, dtype=np.float64), 0.0, 1.0),
        0.0,
    )


def liquid_equivalent_precipitation(
    precip_mm: np.ndarray, f_liq: np.ndarray,
) -> np.ndarray:
    """``P_liq = P * f_liq`` in mm."""
    return np.maximum(
        np.asarray(precip_mm, dtype=np.float64)
        * np.clip(np.asarray(f_liq, dtype=np.float64), 0.0, 1.0),
        0.0,
    )


def snow_water_equivalent_proxy(
    precip_mm: np.ndarray, f_snow: np.ndarray,
) -> np.ndarray:
    """``SWE_proxy = P * f_snow`` in mm."""
    return np.maximum(
        np.asarray(precip_mm, dtype=np.float64)
        * np.clip(np.asarray(f_snow, dtype=np.float64), 0.0, 1.0),
        0.0,
    )
