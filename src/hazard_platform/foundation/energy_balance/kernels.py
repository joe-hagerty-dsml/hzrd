"""Pure-numpy kernels for the Land-Surface Energy Balance engine.

All inputs are 1-D numpy arrays in their stated units; outputs are arrays
of the same length. NaN inputs propagate.

Math follows the master spec:

- T_mean    = 0.5 * (T_min + T_max)
- DeltaT    = T_max - T_min
- R_net     = a1 * SW_in - a2 * T_mean - a3 * humidity_proxy
- T_surface = T_mean + b1 * R_norm + b2 * solar_exposure
              - b3 * wind_cooling - b4 * wetness_cooling
              + b5 * land_cover_heat_modifier
- ET0       = max(0, gamma1*max(0,T_mean) + gamma2*R_norm
                       + gamma3*VPD_norm + gamma4*wind_norm)
- M_thaw    = sigmoid(c1*T_surface + c2*R_norm + c3*warming_rate)
- E_dry     = sigmoid(d1*R_norm + d2*VPD_norm + d3*wind_norm
                       + d4*T_surface_norm - d5*wetness)
- FT_pt     = exp(-(T_surface)^2/(2*sigma^2)) * abs(dT/dt)_norm
"""

from __future__ import annotations

import numpy as np

# --- elementary helpers ----------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _normalize(x: np.ndarray, scale: float) -> np.ndarray:
    """Clip ``x / scale`` into ``[0, 1]`` for use as a unit-less weight."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    return np.clip(np.asarray(x, dtype=np.float64) / scale, 0.0, 1.0)


# --- kernels ---------------------------------------------------------------


def mean_temperature(t_min: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    """``T_mean = 0.5 * (T_min + T_max)``."""
    tn = np.asarray(t_min, dtype=np.float64)
    tx = np.asarray(t_max, dtype=np.float64)
    if tn.shape != tx.shape:
        raise ValueError(f"t_min shape {tn.shape} != t_max shape {tx.shape}")
    return 0.5 * (tn + tx)


def diurnal_range(t_min: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    """``DeltaT = T_max - T_min`` (negative if inputs are crossed)."""
    tn = np.asarray(t_min, dtype=np.float64)
    tx = np.asarray(t_max, dtype=np.float64)
    if tn.shape != tx.shape:
        raise ValueError(f"t_min shape {tn.shape} != t_max shape {tx.shape}")
    return tx - tn


def net_radiation_proxy(
    sw_in_w_m2: np.ndarray,
    *,
    albedo: np.ndarray,
    t_mean_c: np.ndarray,
    humidity_proxy: np.ndarray,
    absorbed_fraction: float,
    longwave_temperature_coef: float,
    longwave_humidity_coef: float,
) -> np.ndarray:
    """Net radiation proxy in W/m^2.

    ``R_net = absorbed_fraction * SW_in * (1 - albedo)
              + longwave_temperature_coef * T_mean_c
              - longwave_humidity_coef * humidity_proxy``

    The longwave term is approximate: a positive temperature contribution
    proxies for outgoing longwave bleed-off being smaller in warmer
    columns; the humidity term proxies for moister atmospheres trapping
    more longwave (we subtract because longwave loss to space is reduced).
    """
    sw = np.asarray(sw_in_w_m2, dtype=np.float64)
    a = np.asarray(albedo, dtype=np.float64)
    t = np.asarray(t_mean_c, dtype=np.float64)
    h = np.asarray(humidity_proxy, dtype=np.float64)
    return (
        absorbed_fraction * sw * (1.0 - a)
        + longwave_temperature_coef * t
        - longwave_humidity_coef * h
    )


def solar_warming_support(solar_exposure: np.ndarray, sw_in_w_m2: np.ndarray) -> np.ndarray:
    """Solar warming support in ``[0, 1]``: terrain-modulated insolation.

    ``solar_warming = solar_exposure * normalize(SW_in / 1000)`` capped to
    ``[0, 1]`` so 1 kW/m^2 maps to a unit shortwave weight.
    """
    se = np.clip(np.asarray(solar_exposure, dtype=np.float64), 0.0, 1.0)
    sw_norm = _normalize(sw_in_w_m2, scale=1000.0)
    return np.clip(se * sw_norm, 0.0, 1.0)


def wind_cooling_support(wind_mps: np.ndarray, z0_m: np.ndarray, *, scale_mps: float) -> np.ndarray:
    """Roughness-modulated wind cooling support in ``[0, 1]``.

    ``wind_cooling = (1 - exp(-wind/scale)) * (1 + log(1 + z0))``
    normalized so flat-water (low z0) at the saturation wind speed maps
    to ~0.6 and very rough land (high z0) maps to ~1.
    """
    if scale_mps <= 0:
        raise ValueError("scale_mps must be positive")
    w = np.asarray(wind_mps, dtype=np.float64)
    z = np.maximum(np.asarray(z0_m, dtype=np.float64), 0.0)
    base = 1.0 - np.exp(-np.clip(w, 0.0, None) / scale_mps)
    rough = 1.0 + np.log1p(z)
    return np.clip(base * rough / np.log1p(2.0 + 1.0), 0.0, 1.0)


def wetness_cooling_support(saturation: np.ndarray, time_of_wetness: np.ndarray) -> np.ndarray:
    """Wetness cooling support in ``[0, 1]``.

    Both inputs assumed to be in ``[0, 1]``. Wet-and-frequently-wet cells
    cool more.
    """
    s = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    t = np.clip(np.asarray(time_of_wetness, dtype=np.float64), 0.0, 1.0)
    return np.clip(s * (1.0 - np.exp(-2.0 * t)), 0.0, 1.0)


def surface_temperature_proxy(
    t_mean_c: np.ndarray,
    *,
    radiation_norm: np.ndarray,
    solar_exposure: np.ndarray,
    wind_cooling: np.ndarray,
    wetness_cooling: np.ndarray,
    land_cover_modifier: np.ndarray,
    b1: float,
    b2: float,
    b3: float,
    b4: float,
    b5: float,
) -> np.ndarray:
    """Surface temperature in degrees C.

    ``T_surface = T_mean + b1*R_norm + b2*solar_exposure
                  - b3*wind_cooling - b4*wetness_cooling + b5*lc_modifier``
    """
    tm = np.asarray(t_mean_c, dtype=np.float64)
    rn = np.asarray(radiation_norm, dtype=np.float64)
    se = np.asarray(solar_exposure, dtype=np.float64)
    wc = np.asarray(wind_cooling, dtype=np.float64)
    wt = np.asarray(wetness_cooling, dtype=np.float64)
    lc = np.asarray(land_cover_modifier, dtype=np.float64)
    return tm + b1 * rn + b2 * se - b3 * wc - b4 * wt + b5 * lc


def melt_support(
    t_surface_c: np.ndarray,
    *,
    radiation_norm: np.ndarray,
    temp_scale_c: float,
    rad_weight: float,
) -> np.ndarray:
    """Melt support in ``[0, 1]``.

    Only positive surface temperatures contribute; radiation adds on top.
    """
    if temp_scale_c <= 0:
        raise ValueError("temp_scale_c must be positive")
    ts = np.asarray(t_surface_c, dtype=np.float64)
    rn = np.clip(np.asarray(radiation_norm, dtype=np.float64), 0.0, 1.0)
    temp_term = np.clip(ts / temp_scale_c, 0.0, 1.0)
    return np.clip(temp_term + rad_weight * rn, 0.0, 1.0)


def thaw_support(
    t_surface_c: np.ndarray,
    *,
    radiation_norm: np.ndarray,
    warming_rate_c_per_day: np.ndarray,
    temp_scale_c: float,
    rad_weight: float,
    warming_weight: float,
) -> np.ndarray:
    """Thaw support in ``[0, 1]``.

    Combines positive surface temperature, radiation, and the rising-edge
    warming rate (``max(0, dT/dt)``).
    """
    if temp_scale_c <= 0:
        raise ValueError("temp_scale_c must be positive")
    ts = np.asarray(t_surface_c, dtype=np.float64)
    rn = np.clip(np.asarray(radiation_norm, dtype=np.float64), 0.0, 1.0)
    wr = np.maximum(np.asarray(warming_rate_c_per_day, dtype=np.float64), 0.0)
    temp_term = np.clip(ts / temp_scale_c, 0.0, 1.0)
    warming_norm = np.clip(wr / temp_scale_c, 0.0, 1.0)
    return np.clip(
        0.5 * temp_term + rad_weight * rn + warming_weight * warming_norm,
        0.0, 1.0,
    )


def warming_rate(t_surface_c: np.ndarray) -> np.ndarray:
    """Daily forward-difference warming rate in C/day; first sample 0."""
    ts = np.asarray(t_surface_c, dtype=np.float64)
    out = np.zeros(ts.shape, dtype=np.float64)
    # Difference along the time (last) axis, so a panel differences each
    # cell against itself. Identical to the 1-D form for one series.
    if ts.shape[-1] > 1:
        out[..., 1:] = ts[..., 1:] - ts[..., :-1]
    return out


def drying_energy_support(
    *,
    radiation_norm: np.ndarray,
    vpd_norm: np.ndarray,
    wind_norm: np.ndarray,
    t_surface_c: np.ndarray,
    saturation: np.ndarray,
) -> np.ndarray:
    """Drying-energy support in ``[0, 1]`` via a logistic combiner.

    Higher radiation, VPD, wind, and surface temperature all increase
    drying; high saturation lowers it.
    """
    rn = np.clip(np.asarray(radiation_norm, dtype=np.float64), 0.0, 1.0)
    vn = np.clip(np.asarray(vpd_norm, dtype=np.float64), 0.0, 1.0)
    wn = np.clip(np.asarray(wind_norm, dtype=np.float64), 0.0, 1.0)
    tn = np.clip(np.asarray(t_surface_c, dtype=np.float64) / 30.0, -0.5, 1.0)
    sat = np.clip(np.asarray(saturation, dtype=np.float64), 0.0, 1.0)
    z = 1.0 * rn + 1.5 * vn + 0.5 * wn + 0.5 * tn - 1.5 * sat - 0.5
    return _sigmoid(z)


def evaporative_demand(
    *,
    net_radiation: np.ndarray,
    vpd_kpa: np.ndarray,
) -> np.ndarray:
    """Evaporative demand in mm/day.

    Simplified Penman-style proxy: ``E = 0.04 * R_net/1MJ + 0.5 * VPD``.
    """
    rn = np.asarray(net_radiation, dtype=np.float64) / 1.0e6  # W/m^2 -> MJ/m^2/s rough
    vp = np.maximum(np.asarray(vpd_kpa, dtype=np.float64), 0.0)
    return np.clip(0.04 * rn * 86400.0 + 0.5 * vp, 0.0, None)


def reference_et_simplified(
    *,
    t_mean_c: np.ndarray,
    radiation_norm: np.ndarray,
    vpd_norm: np.ndarray,
    wind_norm: np.ndarray,
    temperature_coef: float,
    radiation_coef: float,
    vpd_coef: float,
    wind_coef: float,
) -> np.ndarray:
    """Simplified-linear ET0 (mm/day).

    ``ET0 = max(0, gamma_t * max(0, T_mean) + gamma_r * R_norm
                  + gamma_v * VPD_norm + gamma_w * wind_norm)``
    """
    t = np.maximum(np.asarray(t_mean_c, dtype=np.float64), 0.0)
    rn = np.clip(np.asarray(radiation_norm, dtype=np.float64), 0.0, 1.0)
    vn = np.clip(np.asarray(vpd_norm, dtype=np.float64), 0.0, 1.0)
    wn = np.clip(np.asarray(wind_norm, dtype=np.float64), 0.0, 1.0)
    return np.clip(
        temperature_coef * t
        + radiation_coef * rn
        + vpd_coef * vn
        + wind_coef * wn,
        0.0, None,
    )


def reference_et_hargreaves(
    *,
    t_mean_c: np.ndarray,
    t_min_c: np.ndarray,
    t_max_c: np.ndarray,
    extraterrestrial_radiation_mj_m2_day: np.ndarray,
) -> np.ndarray:
    """Hargreaves ET0 (mm/day).

    ``ET0 = 0.0023 * Ra * sqrt(T_max - T_min) * (T_mean + 17.8)``.
    """
    tn = np.asarray(t_min_c, dtype=np.float64)
    tx = np.asarray(t_max_c, dtype=np.float64)
    tm = np.asarray(t_mean_c, dtype=np.float64)
    ra = np.asarray(extraterrestrial_radiation_mj_m2_day, dtype=np.float64)
    delta = np.maximum(tx - tn, 0.0)
    return np.clip(0.0023 * ra * np.sqrt(delta) * (tm + 17.8), 0.0, None)


def freeze_thaw_transition_support(
    t_surface_c: np.ndarray,
    *,
    sigma_c: float,
) -> np.ndarray:
    """Continuous freeze-thaw transition support in ``[0, 1]``.

    ``FT_pt = exp(-T_surface^2 / (2*sigma^2)) * |dT/dt|_norm``

    Crossings of 0 deg C with large warming or cooling rates produce the
    largest support; far-from-zero temperatures contribute almost nothing.
    """
    if sigma_c <= 0:
        raise ValueError("sigma_c must be positive")
    ts = np.asarray(t_surface_c, dtype=np.float64)
    proximity = np.exp(-(ts ** 2) / (2.0 * sigma_c ** 2))
    rate = np.zeros(ts.shape, dtype=np.float64)
    # Along the time (last) axis; see warming_rate.
    if ts.shape[-1] > 1:
        rate[..., 1:] = np.abs(ts[..., 1:] - ts[..., :-1])
    rate_norm = np.clip(rate / max(sigma_c, 1e-6), 0.0, 1.0)
    return np.clip(proximity * rate_norm, 0.0, 1.0)
