"""Icing efficiency support builder.

Section H:
- eta_ice(x,t) = f(T_mean, RH, V) — fraction of impinging water that freezes
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hazard_platform.features.ice_support.config import IcingClippingConfig, IcingEfficiencyConfig


def compute_icing_efficiency(
    t_mean: pd.Series,
    humidity_pct: pd.Series,
    wind_speed_mps: pd.Series,
    cfg: IcingEfficiencyConfig,
    clipping: IcingClippingConfig,
) -> pd.Series:
    """Compute icing efficiency index.

    eta_ice = temp_factor * humidity_factor * wind_factor

    Temperature factor: Gaussian centered on optimal icing temperature.
    Humidity factor: ramps above threshold.
    Wind factor: moderate wind aids icing; high wind causes shedding.

    Args:
        t_mean: Mean temperature (C).
        humidity_pct: Mean relative humidity (%).
        wind_speed_mps: Mean wind speed (m/s).
        cfg: Icing efficiency configuration.
        clipping: Clipping bounds.

    Returns:
        Icing efficiency index [0, 1].
    """
    # Temperature factor: Gaussian peak at optimal_temp_c
    temp_factor = np.exp(-0.5 * ((t_mean - cfg.optimal_temp_c) / cfg.temp_sigma_c) ** 2)

    # Humidity factor: 0 below threshold, ramp to 1 above
    hum_factor = np.clip(
        (humidity_pct - cfg.rh_threshold_pct) / (100.0 - cfg.rh_threshold_pct + 1e-10),
        0.0, 1.0,
    )

    # Wind factor: peaks at optimal, drops at high wind (shedding)
    wind_norm = wind_speed_mps / (cfg.wind_max_mps + 1e-10)
    optimal_norm = cfg.wind_optimal_mps / (cfg.wind_max_mps + 1e-10)
    wind_factor = np.exp(-2.0 * (wind_norm - optimal_norm) ** 2)
    wind_factor = np.clip(wind_factor, 0.0, 1.0)

    eta = temp_factor * hum_factor * wind_factor
    return pd.Series(
        np.clip(eta, clipping.icing_efficiency_min, clipping.icing_efficiency_max),
        index=t_mean.index,
    ).round(4)
