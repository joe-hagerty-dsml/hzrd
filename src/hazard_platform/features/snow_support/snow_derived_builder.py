"""Derived snow support builders.

All equations from Section G of the spec.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.snow_support.config import (
    PrecipPhaseConfig, SnowClippingConfig, SnowDensityConfig,
    StickingEfficiencyConfig, WetSnowTempConfig,
)


def compute_wet_snow_temp_band(
    t_mean: pd.Series, cfg: WetSnowTempConfig, clipping: SnowClippingConfig,
) -> pd.Series:
    """T_wet_band(x,t) = exp(-((T_mean - T_wet)^2)/(2*sigma^2)).

    Gaussian centered on wet-snow optimal temperature.
    """
    band = np.exp(-((t_mean - cfg.t_wet_c) ** 2) / (2 * cfg.sigma_c ** 2))
    return pd.Series(np.clip(band, clipping.wet_band_min, clipping.wet_band_max),
                     index=t_mean.index).round(4)


def compute_precip_phase(
    t_mean: pd.Series, cfg: PrecipPhaseConfig,
) -> pd.DataFrame:
    """P_snow_frac = f(T_mean). Linear partition.

    Returns DataFrame with snow_fraction, rain_fraction.
    """
    rng = cfg.rain_threshold_c - cfg.snow_threshold_c
    if rng < 1e-10:
        rain = np.where(t_mean >= cfg.rain_threshold_c, 1.0, 0.0)
    else:
        rain = np.clip((t_mean - cfg.snow_threshold_c) / rng, 0.0, 1.0)
    return pd.DataFrame({
        "snow_fraction": np.round(1.0 - rain, 4),
        "rain_fraction": np.round(rain, 4),
    }, index=t_mean.index)


def compute_wet_snow_precip(
    precip_mm: pd.Series, snow_fraction: pd.Series,
    wet_band: pd.Series,
) -> pd.Series:
    """P_wet_snow(x,t) = P * P_snow_frac * T_wet_band."""
    return (precip_mm * snow_fraction * wet_band).clip(lower=0.0).round(3)


def compute_sticking_efficiency(
    wet_band: pd.Series, rh_pct: pd.Series, wind_mps: pd.Series,
    cfg: StickingEfficiencyConfig, clipping: SnowClippingConfig,
) -> pd.Series:
    """eta_snow = f_T(wet_band) * f_RH(RH) * f_V(V).

    Temperature: uses wet_band directly (already peaked near freezing).
    Humidity: ramp above threshold.
    Wind: bell-shaped, peaks at optimal, drops at high wind.
    """
    rh_score = np.clip(
        (rh_pct - cfg.rh_threshold_pct) / (100.0 - cfg.rh_threshold_pct + 1e-10), 0.0, 1.0)
    w_norm = wind_mps / (cfg.wind_max_mps + 1e-10)
    opt_norm = cfg.wind_optimal_mps / (cfg.wind_max_mps + 1e-10)
    wind_score = np.clip(np.exp(-2.0 * (w_norm - opt_norm) ** 2), 0.0, 1.0)
    eta = wet_band * rh_score * wind_score
    return pd.Series(np.clip(eta, clipping.sticking_min, clipping.sticking_max),
                     index=wet_band.index).round(4)


def compute_wetness_retention(
    rh_pct: pd.Series, wet_band: pd.Series, clipping: SnowClippingConfig,
    rh_threshold: float = 70.0,
) -> pd.Series:
    """W_ret(x,t) = g1(RH) * g2(T_wet_band)."""
    rh_score = np.clip(
        (rh_pct - rh_threshold) / (100.0 - rh_threshold + 1e-10), 0.0, 1.0)
    w_ret = rh_score * wet_band
    return pd.Series(np.clip(w_ret, clipping.retention_min, clipping.retention_max),
                     index=rh_pct.index).round(4)


def compute_radial_snow_baseline(
    wet_snow_precip: pd.Series, sticking: pd.Series,
    retention: pd.Series, clipping: SnowClippingConfig,
) -> pd.Series:
    """S_base(x,t) = P_wet_snow * eta_snow * W_ret.

    Multiplicative: all three must be present for accretion.
    Normalized to [0,1] by dividing by the max.
    """
    raw = wet_snow_precip * sticking * retention
    raw_max = raw.max()
    if raw_max > 1e-10:
        normalized = raw / raw_max
    else:
        normalized = pd.Series(0.0, index=raw.index)
    return normalized.clip(clipping.baseline_min, clipping.baseline_max).round(4)


def compute_snow_density(
    t_mean: pd.Series, rh_pct: pd.Series, cfg: SnowDensityConfig,
) -> pd.Series:
    """rho_snow = f(T_mean, RH). Higher near 0C and high humidity.

    Uses Gaussian temperature factor centered at T_ref, scaled between
    rho_min and rho_max, with humidity boost.
    """
    temp_factor = np.exp(-0.5 * ((t_mean - cfg.t_ref_c) / cfg.t_sigma_c) ** 2)
    rh_factor = np.clip(rh_pct / 100.0, 0.0, 1.0)
    rho = cfg.rho_min_kg_m3 + (cfg.rho_max_kg_m3 - cfg.rho_min_kg_m3) * temp_factor * rh_factor
    return rho.clip(cfg.rho_min_kg_m3, cfg.rho_max_kg_m3).round(1)
