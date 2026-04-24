"""Temperature transition support builders.

Implements the precursor quantities that signal snow losing adhesion due to
temperature movement: daily warming rate, above-freezing transitions,
rapid-warming flags, wet-snow-band exits, and the bounded temperature-trigger
support used by the downstream Snow Shedding Support Model.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from hazard_platform.features.snow_shedding_support.config import (
    SheddingClippingConfig, TemperatureTransitionConfig,
)

logger = logging.getLogger(__name__)

_H3 = "h3_index_res9"
_DATE = "date"


# ───────────────────────────────────────────────────────────────────────────
# Daily warming rate + rapid-warming flag
# ───────────────────────────────────────────────────────────────────────────


def compute_temperature_transition(
    mean_temp: pd.DataFrame,
    cfg: TemperatureTransitionConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Compute daily ΔT, warming rate, and transition magnitude per cell.

    Args:
        mean_temp: DataFrame with ``h3_index_res9, date, temperature_mean_c``.
        cfg: Temperature transition config.
        clip: Clipping bounds for warming rate.

    Returns:
        DataFrame with columns
        ``h3_index_res9, date, delta_t_mean_c, warming_rate_c_per_day,
         rapid_warming_flag, transition_magnitude``.
    """
    df = mean_temp[[_H3, _DATE, "temperature_mean_c"]].copy()
    df = df.sort_values([_H3, _DATE]).reset_index(drop=True)

    delta = df.groupby(_H3)["temperature_mean_c"].diff()
    # Warming rate is ΔT per 1 day (dataset is daily); fill first day with 0
    rate = delta.fillna(0.0).clip(
        lower=clip.warming_rate_min_c_per_day,
        upper=clip.warming_rate_max_c_per_day,
    )

    rapid = rate >= cfg.rapid_warming_rate_c_per_day
    # Smooth transition magnitude — logistic squashing of warming rate
    z = cfg.transition_sigmoid_scale * (rate - 0.0)
    magnitude = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    out = pd.DataFrame({
        _H3: df[_H3],
        _DATE: df[_DATE],
        "delta_t_mean_c": delta.fillna(0.0).round(3).values,
        "warming_rate_c_per_day": rate.round(3).values,
        "rapid_warming_flag": rapid.values,
        "transition_magnitude": np.round(np.clip(magnitude, 0.0, 1.0), 4),
    })
    return out


# ───────────────────────────────────────────────────────────────────────────
# Above-freezing transition
# ───────────────────────────────────────────────────────────────────────────


def compute_above_freezing_transition(
    mean_temp: pd.DataFrame,
    cfg: TemperatureTransitionConfig,
) -> pd.DataFrame:
    """Detect freezing-line crossings and margin above freezing.

    Returns columns
    ``crossed_freezing, above_freezing_flag, above_freezing_margin_c``.
    """
    df = mean_temp[[_H3, _DATE, "temperature_mean_c"]].copy()
    df = df.sort_values([_H3, _DATE]).reset_index(drop=True)

    t = df["temperature_mean_c"]
    above = t > cfg.freezing_threshold_c
    prev_above = above.groupby(df[_H3]).shift(1).fillna(False)
    crossed = above & (~prev_above)
    margin = (t - cfg.freezing_threshold_c).clip(lower=0.0).round(3)

    return pd.DataFrame({
        _H3: df[_H3], _DATE: df[_DATE],
        "crossed_freezing": crossed.values,
        "above_freezing_flag": above.values,
        "above_freezing_margin_c": margin.values,
    })


# ───────────────────────────────────────────────────────────────────────────
# Wet-snow-band exit support
# ───────────────────────────────────────────────────────────────────────────


def compute_freezing_exit(
    mean_temp: pd.DataFrame,
    cfg: TemperatureTransitionConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Detect exits from the wet-snow sticking band with a bounded support score.

    An exit occurs when the cell transitions from inside the band
    ``[wet_snow_band_lower_c, wet_snow_band_upper_c]`` to outside it.
    The ``wet_band_exit_support`` is a [0,1] magnitude of the exit.

    Returns columns
    ``exited_wet_snow_band, exit_direction, wet_band_exit_support``.
    """
    df = mean_temp[[_H3, _DATE, "temperature_mean_c"]].copy()
    df = df.sort_values([_H3, _DATE]).reset_index(drop=True)

    t = df["temperature_mean_c"]
    inside = (t >= cfg.wet_snow_band_lower_c) & (t <= cfg.wet_snow_band_upper_c)
    prev_inside = inside.groupby(df[_H3]).shift(1).fillna(False)
    exited = prev_inside & (~inside)

    # Direction: "warming" if current T > upper band, else "cooling" if below lower
    direction = np.where(
        exited & (t > cfg.wet_snow_band_upper_c), "warming",
        np.where(exited & (t < cfg.wet_snow_band_lower_c), "cooling", "none"),
    )

    # Support magnitude = bounded distance outside the band
    band_half = (cfg.wet_snow_band_upper_c - cfg.wet_snow_band_lower_c) / 2.0
    band_center = (cfg.wet_snow_band_upper_c + cfg.wet_snow_band_lower_c) / 2.0
    distance_outside = np.maximum(0.0, np.abs(t - band_center) - band_half)
    # Normalize by (band_half + 3C) so 3C outside gives ~0.75 support
    norm = distance_outside / (band_half + 3.0)
    support = np.where(exited, np.clip(norm, clip.trigger_min, clip.trigger_max), 0.0)

    return pd.DataFrame({
        _H3: df[_H3], _DATE: df[_DATE],
        "exited_wet_snow_band": exited.values,
        "exit_direction": direction,
        "wet_band_exit_support": np.round(support, 4),
    })


# ───────────────────────────────────────────────────────────────────────────
# Unified temperature-trigger support
# ───────────────────────────────────────────────────────────────────────────


def compute_temperature_trigger_support(
    transition: pd.DataFrame,
    above_freezing: pd.DataFrame,
    freezing_exit: pd.DataFrame,
    cfg: TemperatureTransitionConfig,
    clip: SheddingClippingConfig,
) -> pd.DataFrame:
    """Combine the three temperature-related support signals into a [0,1] trigger.

    ``T_trig(x,t) = f(T_mean(x,t), transition(x,t), above_freezing_transition(x,t))``

    Args:
        transition: Output of :func:`compute_temperature_transition`.
        above_freezing: Output of :func:`compute_above_freezing_transition`.
        freezing_exit: Output of :func:`compute_freezing_exit`.
        cfg: Temperature transition config.
        clip: Clipping bounds.

    Returns:
        DataFrame with ``h3_index_res9, date, temperature_trigger_support``.
    """
    merged = transition.merge(above_freezing, on=[_H3, _DATE]).merge(
        freezing_exit, on=[_H3, _DATE])

    # Sigmoid on above-freezing margin — more aggressive than transition magnitude
    z = (merged["above_freezing_margin_c"] - cfg.transition_sigmoid_center_c) * cfg.transition_sigmoid_scale
    afm_support = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    # Base combination: weighted max-like: emphasize whichever is largest
    # but preserve ordering. Weighted sum, renormalized, then clipped.
    combined = (
        0.45 * merged["transition_magnitude"]
        + 0.35 * afm_support
        + 0.20 * merged["wet_band_exit_support"]
    )
    support = np.clip(combined, clip.trigger_min, clip.trigger_max).round(4)

    return pd.DataFrame({
        _H3: merged[_H3], _DATE: merged[_DATE],
        "temperature_trigger_support": support.values,
    })
