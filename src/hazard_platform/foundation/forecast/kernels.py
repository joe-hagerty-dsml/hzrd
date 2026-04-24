"""Pure-numpy kernels for Forecast Translation."""

from __future__ import annotations

import numpy as np


def horizon_bucket_from_hours(horizon_hours: np.ndarray) -> np.ndarray:
    """Map horizon_hours to a short_term / medium_term / long_term bucket."""
    raise NotImplementedError


def ensemble_probability_exceed(members: np.ndarray, threshold: float) -> np.ndarray:
    """P(H > h*) = (1/M) sum_m 1[H_m > h*] across ensemble members axis."""
    raise NotImplementedError


def align_valid_time(
    issue_time: np.ndarray,
    horizon_hours: np.ndarray,
) -> np.ndarray:
    """Compute forecast_valid_time = issue_time + horizon_hours * 1h."""
    raise NotImplementedError


def state_initialize(
    historical_state: np.ndarray,
    forecast_start_time: np.datetime64,
) -> np.ndarray:
    """Select the most recent analyzed state preceding forecast_start_time."""
    raise NotImplementedError
