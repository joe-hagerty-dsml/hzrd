"""Pure-numpy kernels for the Hydrologic State engine.

Math from the master spec:

- C_store(x)        = AWC(x)
- I_cap(x)          = HSG-table lookup (mm/day)
- C_runoff(x,t)     = base_HSG + slope_factor*slope + sat_factor*saturation
- R(x,t)            = P(x,t) * C_runoff
- P_eff             = P - R
- I(x,t)            = min(P_eff, I_cap, C_store - S)
- D(x,t)            = k_drain * max(0, S - S_field_capacity)
- S(t+1)            = clip(S(t) + I - ET_a - D + L_net, 0, C_store)
- ET_a              = ET0 * Sat   (water-stress reduction)
- Sat(x,t)          = S / C_store
- L_net             = eta * (S_neighbors_mean - S_self)   [bounded]
- Pond(x,t)         = f(R*FA, slope, drainage_class, TWI)
- GW(t+1)           = (1-alpha)*GW(t) + alpha * sigmoid(Sat + D + TWI/10)
- W_p,k             = rolling_mean(Sat, k)
- AP_k              = rolling_sum(P, k)
- CWD               = max(0, ET0 - P_eff)

The rolling primitives (W_p, AP) reuse
:mod:`hazard_platform.foundation.temporal.rolling`.
"""

from __future__ import annotations

import numpy as np

from hazard_platform.foundation.temporal import rolling


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def storage_capacity(awc_mm: np.ndarray) -> np.ndarray:
    """Soil storage capacity == AWC (mm)."""
    return np.maximum(np.asarray(awc_mm, dtype=np.float64), 0.0)


def infiltration_capacity_from_hsg(
    hsg: np.ndarray,
    *,
    hsg_to_value: dict[str, float],
    default: float,
) -> np.ndarray:
    """Look up infiltration capacity (mm/day) per HSG class."""
    arr = np.asarray(hsg)
    out = np.full(arr.shape, default, dtype=np.float64)
    for k, v in hsg_to_value.items():
        out[arr == k] = v
    return out


def runoff_coefficient(
    *,
    hsg: np.ndarray,
    slope_deg: np.ndarray,
    saturation: np.ndarray,
    hsg_to_base: dict[str, float],
    base_default: float,
    slope_factor: float,
    saturation_factor: float,
) -> np.ndarray:
    """``C_runoff = base_HSG + slope_factor*slope + sat_factor*saturation``.

    Clipped to ``[0, 1]``.
    """
    base = np.full(np.asarray(hsg).shape, base_default, dtype=np.float64)
    for k, v in hsg_to_base.items():
        base[np.asarray(hsg) == k] = v
    slope = np.asarray(slope_deg, dtype=np.float64)
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    return np.clip(base + slope_factor * slope + saturation_factor * sat, 0.0, 1.0)


def surface_runoff(precip_mm: np.ndarray, runoff_coef: np.ndarray) -> np.ndarray:
    """``R = P * C_runoff``."""
    return np.maximum(
        np.asarray(precip_mm, dtype=np.float64)
        * np.asarray(runoff_coef, dtype=np.float64),
        0.0,
    )


def effective_precipitation(precip_mm: np.ndarray, runoff_mm: np.ndarray) -> np.ndarray:
    """``P_eff = max(0, P - R)``."""
    return np.maximum(
        np.asarray(precip_mm, dtype=np.float64) - np.asarray(runoff_mm, dtype=np.float64),
        0.0,
    )


def actual_infiltration(
    *,
    p_eff_mm: np.ndarray,
    i_cap_mm: np.ndarray,
    capacity_remaining_mm: np.ndarray,
) -> np.ndarray:
    """``I = min(P_eff, I_cap, C_store - S)``, non-negative."""
    a = np.asarray(p_eff_mm, dtype=np.float64)
    b = np.asarray(i_cap_mm, dtype=np.float64)
    c = np.maximum(np.asarray(capacity_remaining_mm, dtype=np.float64), 0.0)
    return np.maximum(np.minimum(np.minimum(a, b), c), 0.0)


def drainage_above_field_capacity(
    storage_mm: np.ndarray,
    *,
    field_capacity_mm: np.ndarray,
    k_drain: float,
) -> np.ndarray:
    """``D = k_drain * max(0, S - S_field_capacity)``."""
    if k_drain < 0:
        raise ValueError("k_drain must be non-negative")
    s = np.asarray(storage_mm, dtype=np.float64)
    fc = np.asarray(field_capacity_mm, dtype=np.float64)
    return np.maximum(k_drain * (s - fc), 0.0)


def actual_evapotranspiration(
    et0_mm: np.ndarray,
    saturation: np.ndarray,
) -> np.ndarray:
    """ET_a = ET0 * Sat (simple water-stress reduction)."""
    et0 = np.maximum(np.asarray(et0_mm, dtype=np.float64), 0.0)
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    return et0 * sat


def soil_saturation(storage_mm: np.ndarray, capacity_mm: np.ndarray) -> np.ndarray:
    """``Sat = S / C_store``, clipped to ``[0, 1]``."""
    s = np.asarray(storage_mm, dtype=np.float64)
    c = np.asarray(capacity_mm, dtype=np.float64)
    out = np.zeros(s.shape, dtype=np.float64)
    pos = c > 0
    out[pos] = np.clip(s[pos] / c[pos], 0.0, 1.0)
    return out


def update_soil_storage(
    storage_prev_mm: np.ndarray,
    *,
    infiltration_mm: np.ndarray,
    eta_mm: np.ndarray,
    drain_mm: np.ndarray,
    lateral_net_mm: np.ndarray,
    capacity_mm: np.ndarray,
) -> np.ndarray:
    """``S(t+1) = clip(S(t) + I - ET_a - D + L_net, 0, C_store)``."""
    s = np.asarray(storage_prev_mm, dtype=np.float64)
    new = (
        s
        + np.asarray(infiltration_mm, dtype=np.float64)
        - np.asarray(eta_mm, dtype=np.float64)
        - np.asarray(drain_mm, dtype=np.float64)
        + np.asarray(lateral_net_mm, dtype=np.float64)
    )
    return np.clip(new, 0.0, np.asarray(capacity_mm, dtype=np.float64))


def lateral_net_flow(
    storage_mm: np.ndarray,
    neighbor_storage_mean_mm: np.ndarray,
    *,
    eta: float,
    bound_mm: float = 50.0,
) -> np.ndarray:
    """``L_net = eta * (S_neighbors_mean - S_self)``, bounded.

    Spec form is per-neighbor-weighted; this is the area-mean
    simplification used until the spatial neighbor framework lands.
    """
    diff = np.asarray(neighbor_storage_mean_mm, dtype=np.float64) - np.asarray(
        storage_mm, dtype=np.float64
    )
    return np.clip(eta * diff, -bound_mm, bound_mm)


def flow_concentration(
    runoff_mm: np.ndarray, flow_accumulation: np.ndarray,
) -> np.ndarray:
    """``Flow = R * FlowAccum``."""
    return np.maximum(
        np.asarray(runoff_mm, dtype=np.float64)
        * np.maximum(np.asarray(flow_accumulation, dtype=np.float64), 0.0),
        0.0,
    )


def ponding_proxy(
    *,
    flow_concentration_mm: np.ndarray,
    slope_deg: np.ndarray,
    twi: np.ndarray,
) -> np.ndarray:
    """Pond proxy in mm.

    Higher when flow concentrates, slope is gentle, and TWI is high.
    """
    flow = np.maximum(np.asarray(flow_concentration_mm, dtype=np.float64), 0.0)
    slope = np.maximum(np.asarray(slope_deg, dtype=np.float64), 0.0)
    twi_n = np.clip(np.asarray(twi, dtype=np.float64) / 15.0, 0.0, 1.0)
    slope_factor = 1.0 / (1.0 + slope)  # 1 at flat, decays with slope
    return np.maximum(flow * slope_factor * (0.5 + 0.5 * twi_n), 0.0)


def shallow_groundwater_proxy(
    gw_prev: np.ndarray,
    *,
    saturation: np.ndarray,
    drainage_mm: np.ndarray,
    twi: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """``GW(t+1) = (1 - alpha) * GW(t) + alpha * sigmoid(Sat + D/50 + TWI/15 - 1)``.

    Returns a unit-interval proxy (0 = deep water table, 1 = at surface).
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    target = _sigmoid(
        np.asarray(saturation, dtype=np.float64)
        + np.asarray(drainage_mm, dtype=np.float64) / 50.0
        + np.asarray(twi, dtype=np.float64) / 15.0
        - 1.0
    )
    return np.clip(
        (1.0 - alpha) * np.asarray(gw_prev, dtype=np.float64) + alpha * target,
        0.0, 1.0,
    )


def wetness_persistence(saturation: np.ndarray, window: int) -> np.ndarray:
    """``W_p,k(t) = rolling_mean(Sat, k)``."""
    return rolling.rolling_mean(saturation, window)


def wetness_persistence_partial(
    saturation: np.ndarray, window: int,
) -> np.ndarray:
    """:func:`wetness_persistence` over PARTIAL windows during spin-up.

    Identical from ``t >= window`` onward; before that it averages however
    much record exists rather than returning NaN. Use this when the result
    feeds a composite score - see
    :func:`foundation.temporal.rolling.rolling_mean_partial`.
    """
    return rolling.rolling_mean_partial(saturation, window)


def antecedent_precipitation(precip_mm: np.ndarray, window: int) -> np.ndarray:
    """``AP_k(t) = sum_{i=0}^{k-1} P(t-i)``."""
    return rolling.rolling_sum(precip_mm, window)


def antecedent_precipitation_partial(
    precip_mm: np.ndarray, window: int,
) -> np.ndarray:
    """:func:`antecedent_precipitation` over PARTIAL windows during spin-up.

    Identical from ``t >= window`` onward; before that it totals however much
    record exists rather than returning NaN.
    """
    return rolling.rolling_sum_partial(precip_mm, window)


def climatic_water_deficit(et0_mm: np.ndarray, p_eff_mm: np.ndarray) -> np.ndarray:
    """``CWD = max(0, ET0 - P_eff)``."""
    return np.maximum(
        np.asarray(et0_mm, dtype=np.float64) - np.asarray(p_eff_mm, dtype=np.float64),
        0.0,
    )
