"""Extreme-value analysis on the hazard time series.

Implements the canonical **peaks-over-threshold (POT) + Generalised
Pareto Distribution (GPD)** estimator and the return-level formula
(Coles 2001), which converts a year of daily hazard observations into
the "what's the 25-year peak?" curve every EP / asset-condition
workflow eventually asks for.

The estimator:

  1. Fix a high quantile (default 0.95) of the hazard series as the POT
     threshold ``u``; exceedances above ``u`` are assumed to follow a GPD.
  2. Fit ``GPD(scale=σ, shape=ξ)`` to the exceedances by MLE
     (:func:`scipy.stats.genpareto.fit`).
  3. Convert any return period ``T`` (years) to its return level:

         x_T = u + (σ / ξ) · [ (T · n_y · ζ_u)^ξ − 1 ]

     where ``n_y`` is the number of observations per year (365 for daily
     data) and ``ζ_u = #exceedances / #observations`` is the rate of POT
     events.

Public surface:

- :func:`peaks_over_threshold` — exceedance values + threshold ``u``.
- :func:`fit_gpd` — MLE GPD fit on exceedances.
- :func:`return_levels` — convert return periods to return levels.
- :func:`return_level_curve` — convenience: end-to-end POT fit + curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class GPDFit:
    """Result of a generalised-Pareto MLE fit."""

    shape: float
    scale: float
    threshold: float
    rate: float           # P(X > u): #exceedances / #observations
    n_exceedances: int
    n_total: int

    def quantile(self, p: float) -> float:
        """GPD-conditional quantile  Q(p | X > u)."""
        xi, sigma = self.shape, self.scale
        if abs(xi) < 1e-9:
            return -sigma * np.log(1 - p)
        return (sigma / xi) * ((1 - p) ** (-xi) - 1)


def peaks_over_threshold(
    series: np.ndarray | pd.Series, *, quantile: float = 0.95,
) -> tuple[np.ndarray, float]:
    """Return ``(exceedances, threshold)`` for the high-quantile POT cut."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([]), float("nan")
    u = float(np.quantile(x, quantile))
    exc = x[x > u] - u
    return exc, u


def fit_gpd(
    series: np.ndarray | pd.Series, *,
    threshold_quantile: float = 0.95,
) -> GPDFit:
    """Fit a GPD to peaks over the ``threshold_quantile`` of ``series``."""
    from scipy.stats import genpareto

    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n_total = int(x.size)
    exc, u = peaks_over_threshold(x, quantile=threshold_quantile)
    if exc.size < 5:
        return GPDFit(shape=0.0, scale=float("nan"), threshold=u,
                       rate=0.0, n_exceedances=int(exc.size), n_total=n_total)
    # genpareto.fit returns (shape, loc, scale); we force loc=0 because we've
    # already subtracted the threshold from the exceedances.
    shape, _loc, scale = genpareto.fit(exc, floc=0)
    return GPDFit(
        shape=float(shape), scale=float(scale), threshold=u,
        rate=float(exc.size / n_total),
        n_exceedances=int(exc.size), n_total=n_total,
    )


def return_levels(
    fit: GPDFit,
    return_periods_years: list[int] | np.ndarray,
    *,
    obs_per_year: int = 365,
) -> pd.DataFrame:
    """Convert return periods (years) into return levels for the fit."""
    rp = np.asarray(return_periods_years, dtype=np.float64)
    if not np.isfinite(fit.scale) or fit.rate <= 0:
        return pd.DataFrame({
            "return_period_years": rp,
            "return_level": np.full(rp.size, np.nan),
        })
    m = obs_per_year * rp
    xi, sigma, u = fit.shape, fit.scale, fit.threshold
    arg = m * fit.rate
    if abs(xi) < 1e-9:
        x_T = u + sigma * np.log(arg)
    else:
        x_T = u + (sigma / xi) * (arg ** xi - 1.0)
    return pd.DataFrame({
        "return_period_years": rp,
        "return_level": x_T,
    })


def return_level_curve(
    series: np.ndarray | pd.Series,
    *,
    threshold_quantile: float = 0.95,
    return_periods_years=(2, 5, 10, 25, 50, 100),
    obs_per_year: int = 365,
) -> tuple[GPDFit, pd.DataFrame]:
    """End-to-end: POT cut + GPD fit + return levels."""
    fit = fit_gpd(series, threshold_quantile=threshold_quantile)
    df = return_levels(fit, list(return_periods_years), obs_per_year=obs_per_year)
    return fit, df
