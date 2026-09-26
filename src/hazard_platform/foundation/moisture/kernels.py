"""Pure-numpy kernels for the Moisture / Wetness Regime engine.

Math from the master spec:

- W(t)    = 1 if RH(t) >= RH_thr OR P(t) > P_thr else 0
- TOW_k(t)= (1/k) * sum_{i=0}^{k-1} W(t-i)
- WD_k(t) = sum_{i=1}^{k-1} 1[W(t-i) != W(t-i-1)]
- HP_k(t) = rolling_mean(RH(t), k)
- Cond    = sigmoid(a*RH_norm - b*(T_air-T_dew) - c*wind_norm - d*rad_norm)
- DryRate = sigmoid(d1*VPD_norm + d2*wind_norm + d3*rad_norm + d4*T_norm)
- Ret     = W * RH_norm * (1 - wind_norm) * (1 - rad_norm)
            scaled by canopy fraction

The rolling-window primitives are delegated to
:mod:`hazard_platform.foundation.temporal.rolling` to keep the math
canonical across the platform.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.temporal import rolling

_RH_NORM_SCALE = 100.0
_VPD_NORM_SCALE_KPA = 4.0
_WIND_NORM_SCALE_MPS = 15.0
_RAD_NORM_SCALE_W = 800.0
_TEMP_NORM_SCALE_C = 30.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _norm(x: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float64) / scale, 0.0, 1.0)


def wetness_indicator(
    rh_pct: np.ndarray,
    precip_mm: np.ndarray,
    *,
    rh_wet_threshold_pct: float,
    precip_wet_threshold_mm: float,
) -> np.ndarray:
    """``W = 1 if RH >= rh_thr OR P > p_thr else 0``."""
    rh = np.asarray(rh_pct, dtype=np.float64)
    p = np.asarray(precip_mm, dtype=np.float64)
    if rh.shape != p.shape:
        raise ValueError(f"rh_pct shape {rh.shape} != precip_mm shape {p.shape}")
    return ((rh >= rh_wet_threshold_pct) | (p > precip_wet_threshold_mm)).astype(np.int64)


def time_of_wetness(wetness: np.ndarray, window: int) -> np.ndarray:
    """``TOW_k(t) = (1/k) * sum_{i=0}^{k-1} W(t-i)``.

    Returns NaN for the first ``window-1`` samples (insufficient history).
    Built on :func:`temporal.rolling.rolling_mean` so wet-fraction
    semantics are identical to the rest of the platform.
    """
    return rolling.rolling_mean(wetness, window)


def time_of_wetness_partial(wetness: np.ndarray, window: int) -> np.ndarray:
    """:func:`time_of_wetness` over PARTIAL windows during spin-up.

    Identical from ``t >= window`` onward; before that it is the wet
    fraction of however much record exists, rather than NaN. Use this when
    the result feeds a composite score - see
    :func:`foundation.temporal.rolling.rolling_mean_partial`.
    """
    return rolling.rolling_mean_partial(wetness, window)


def wet_dry_cycle_count(wetness: np.ndarray, window: int) -> np.ndarray:
    """Count of W-state transitions over the trailing ``window`` samples.

    A transition is any pair ``(W[t-i], W[t-i-1])`` that differ.
    """
    if window < 2:
        raise ValueError("window must be >= 2 to detect transitions")
    w = np.asarray(wetness, dtype=np.float64)
    if w.size == 0:
        return np.zeros(w.shape, dtype=np.float64)
    # Differences along the time (last) axis, so a (n_cells, n_steps)
    # panel compares each cell against itself rather than against its
    # neighbours. Identical to the 1-D form for a single series.
    flips = np.zeros(w.shape, dtype=np.float64)
    flips[..., 1:] = (w[..., 1:] != w[..., :-1]).astype(np.float64)
    return rolling.rolling_sum(flips, window=window)


def wet_dry_cycle_count_partial(wetness: np.ndarray, window: int) -> np.ndarray:
    """:func:`wet_dry_cycle_count` over PARTIAL windows during spin-up.

    Identical from ``t >= window`` onward; before that it counts the
    transitions so far rather than returning NaN. Use this when the count
    feeds a composite score - see
    :func:`foundation.temporal.rolling.rolling_sum_partial`.
    """
    if window < 2:
        raise ValueError("window must be >= 2 to detect transitions")
    w = np.asarray(wetness, dtype=np.float64)
    if w.size == 0:
        return np.zeros(w.shape, dtype=np.float64)
    flips = np.zeros(w.shape, dtype=np.float64)
    flips[..., 1:] = (w[..., 1:] != w[..., :-1]).astype(np.float64)
    return rolling.rolling_sum_partial(flips, window=window)


def humidity_persistence(rh_pct: np.ndarray, window: int) -> np.ndarray:
    """``HP_k(t) = rolling_mean(RH, k)``."""
    return rolling.rolling_mean(rh_pct, window)


def dewpoint_proxy(t_air_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Approximate dewpoint via the simple Lawrence (2005) formula.

    ``T_dew ~= T_air - (100 - RH) / 5``. Accurate to ~1 K for RH > 50%.
    """
    t = np.asarray(t_air_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)
    return t - (100.0 - rh) / 5.0


def condensation_favorability(
    *,
    rh_pct: np.ndarray,
    t_air_minus_dew_c: np.ndarray,
    wind_mps: np.ndarray,
    sw_in_w_m2: np.ndarray,
    rh_coef: float,
    temp_diff_coef: float,
    wind_coef: float,
    radiation_coef: float,
    intercept: float,
) -> np.ndarray:
    """Condensation favorability in ``[0, 1]``.

    Sigmoid of ``a*RH_norm - b*(T_air - T_dew) - c*wind_norm - d*rad_norm + intercept``.
    Negative ``T_air - T_dew`` (surface near saturation) increases the score.
    """
    rh_n = _norm(rh_pct, _RH_NORM_SCALE)
    td = np.asarray(t_air_minus_dew_c, dtype=np.float64)
    w_n = _norm(wind_mps, _WIND_NORM_SCALE_MPS)
    r_n = _norm(sw_in_w_m2, _RAD_NORM_SCALE_W)
    z = (
        rh_coef * rh_n
        - temp_diff_coef * td
        - wind_coef * w_n
        - radiation_coef * r_n
        + intercept
    )
    return _sigmoid(z)


def surface_retention(
    *,
    wetness: np.ndarray,
    rh_pct: np.ndarray,
    wind_mps: np.ndarray,
    sw_in_w_m2: np.ndarray,
    canopy_fraction: np.ndarray,
    canopy_weight: float,
) -> np.ndarray:
    """Surface water retention proxy in ``[0, 1]``.

    High retention when wet, humid, low wind, low radiation, and under
    canopy. Output bounded to ``[0, 1]``.
    """
    w = np.clip(np.asarray(wetness, dtype=np.float64), 0.0, 1.0)
    rh_n = _norm(rh_pct, _RH_NORM_SCALE)
    wind_n = _norm(wind_mps, _WIND_NORM_SCALE_MPS)
    rad_n = _norm(sw_in_w_m2, _RAD_NORM_SCALE_W)
    canopy = np.clip(np.asarray(canopy_fraction, dtype=np.float64), 0.0, 1.0)
    base = w * rh_n * (1.0 - wind_n) * (1.0 - rad_n)
    return np.clip(base + canopy_weight * canopy * w, 0.0, 1.0)


def drying_rate_proxy(
    *,
    vpd_kpa: np.ndarray,
    wind_mps: np.ndarray,
    sw_in_w_m2: np.ndarray,
    t_surface_c: np.ndarray,
    vpd_coef: float,
    wind_coef: float,
    radiation_coef: float,
    temp_coef: float,
    intercept: float,
) -> np.ndarray:
    """Surface drying rate proxy in ``[0, 1]`` (sigmoid).

    Increases with VPD, wind, radiation, and surface temperature.
    """
    v_n = _norm(vpd_kpa, _VPD_NORM_SCALE_KPA)
    w_n = _norm(wind_mps, _WIND_NORM_SCALE_MPS)
    r_n = _norm(sw_in_w_m2, _RAD_NORM_SCALE_W)
    t_n = _norm(t_surface_c, _TEMP_NORM_SCALE_C)
    z = vpd_coef * v_n + wind_coef * w_n + radiation_coef * r_n + temp_coef * t_n + intercept
    return _sigmoid(z)
