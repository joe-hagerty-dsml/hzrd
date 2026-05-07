"""Temporal State and Memory Framework (Level 1B).

Reusable rolling-window, persistence, event-segmentation, lag, hysteresis,
and state-initialization kernels used by every Level 2 foundation engine
and Level 3 hazard model.

All kernels are pure numpy. Pipelines that need DataFrame interop should
groupby spatially and apply these kernels per series.
"""

from __future__ import annotations

from hazard_platform.foundation.temporal.calendar import (
    day_of_year,
    season_label,
    water_year,
)
from hazard_platform.foundation.temporal.config import TemporalFrameworkConfig
from hazard_platform.foundation.temporal.events import segment_events
from hazard_platform.foundation.temporal.hysteresis import hysteretic_state
from hazard_platform.foundation.temporal.lags import lag, make_lag_features
from hazard_platform.foundation.temporal.persistence import (
    consecutive_above,
    consecutive_below,
)
from hazard_platform.foundation.temporal.rolling import (
    rolling_anomaly,
    rolling_cumulative_exposure,
    rolling_exceedance_count,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_percentile,
    rolling_std,
    rolling_sum,
)
from hazard_platform.foundation.temporal.state_init import (
    initialize_from_latest,
    initialize_from_climatology,
)

__all__ = [
    "TemporalFrameworkConfig",
    "consecutive_above",
    "consecutive_below",
    "day_of_year",
    "hysteretic_state",
    "initialize_from_climatology",
    "initialize_from_latest",
    "lag",
    "make_lag_features",
    "rolling_anomaly",
    "rolling_cumulative_exposure",
    "rolling_exceedance_count",
    "rolling_max",
    "rolling_mean",
    "rolling_min",
    "rolling_percentile",
    "rolling_std",
    "rolling_sum",
    "season_label",
    "segment_events",
    "water_year",
]
