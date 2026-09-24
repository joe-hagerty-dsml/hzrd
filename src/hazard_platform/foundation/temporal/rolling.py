"""Trailing rolling-window kernels (pure numpy).

Convention: each function returns an array the same shape as the input.
The first ``window - 1`` outputs are NaN to reflect insufficient history.
NaN inputs are skipped within a window (NaN-aware reductions); a window
that is entirely NaN returns NaN.

**Time is the last axis.** A 1-D input is a single series. A 2-D input is
a *panel* of shape ``(n_series, n_steps)`` — every series is reduced
independently along axis ``-1``, which lets callers process a whole grid
of cells in one vectorized pass instead of looping cell by cell. Higher
dimensions work the same way. 1-D results are bit-identical to the
pre-panel implementation.

The math follows the master spec:

- Rolling mean:  mu_k(t)  = (1/k) * sum_{i=0}^{k-1} X(t-i)
- Rolling sum:   S_k(t)   = sum_{i=0}^{k-1} X(t-i)
- Rolling exc:   E_k(t)   = sum_{i=0}^{k-1} 1[X(t-i) > tau]
- Rolling pct:   P_k,q(t) = quantile_q(X(t-k+1..t))
- Cumulative:    C(t)     = sum_{tau <= t} X(tau)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _check_window(window: int) -> None:
    if not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be a positive int, got {window!r}")


def _as_series(x: np.ndarray) -> np.ndarray:
    """Coerce to at least 1-D float64 with time on the last axis."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("rolling kernels need at least a 1-D series")
    return arr


def _windowed_view(x: np.ndarray, window: int) -> np.ndarray:
    """Sliding-window view over the time (last) axis.

    For a 1-D input of length ``n`` this is ``(n - window + 1, window)``;
    for a ``(c, n)`` panel it is ``(c, n - window + 1, window)``. The
    window always lands on the last axis, so reducers use ``axis=-1``
    regardless of input rank.
    """
    return np.lib.stride_tricks.sliding_window_view(x, window, axis=-1)


def _apply_rolling(
    x: np.ndarray,
    window: int,
    reducer: Callable[..., np.ndarray],
) -> np.ndarray:
    _check_window(window)
    arr = _as_series(x)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if arr.shape[-1] < window:
        return out
    out[..., window - 1 :] = reducer(_windowed_view(arr, window), axis=-1)
    return out


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling mean over ``window`` samples (NaN-aware)."""
    return _apply_rolling(x, window, np.nanmean)


def rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling sum (NaN-aware: NaN counts as 0 within a window)."""
    return _apply_rolling(x, window, np.nansum)


def rolling_max(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling max (NaN-aware)."""
    return _apply_rolling(x, window, np.nanmax)


def rolling_min(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling min (NaN-aware)."""
    return _apply_rolling(x, window, np.nanmin)


def rolling_std(x: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    """Trailing rolling sample standard deviation."""
    _check_window(window)
    arr = _as_series(x)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if arr.shape[-1] < window:
        return out
    out[..., window - 1 :] = np.nanstd(_windowed_view(arr, window), axis=-1, ddof=ddof)
    return out


def rolling_exceedance_count(
    x: np.ndarray, window: int, threshold: float,
) -> np.ndarray:
    """Trailing count of samples strictly above ``threshold``.

    NaN samples are not counted as exceedances.
    """
    _check_window(window)
    arr = _as_series(x)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if arr.shape[-1] < window:
        return out
    flags = (arr > threshold) & ~np.isnan(arr)
    out[..., window - 1 :] = _windowed_view(
        flags.astype(np.float64), window,
    ).sum(axis=-1)
    return out


def rolling_percentile(x: np.ndarray, window: int, q: float) -> np.ndarray:
    """Trailing rolling percentile in ``[0, 100]`` (NaN-aware)."""
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    _check_window(window)
    arr = _as_series(x)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if arr.shape[-1] < window:
        return out
    out[..., window - 1 :] = np.nanpercentile(
        _windowed_view(arr, window), q, axis=-1,
    )
    return out


def rolling_anomaly(x: np.ndarray, climatology: np.ndarray) -> np.ndarray:
    """Element-wise anomaly ``x - climatology``.

    Both arrays must be the same length and aligned in time. Use
    :func:`rolling_mean` or an external climatology source to build the
    climatology series.
    """
    arr = np.asarray(x, dtype=np.float64)
    clim = np.asarray(climatology, dtype=np.float64)
    if arr.shape != clim.shape:
        raise ValueError(
            f"x shape {arr.shape} != climatology shape {clim.shape}"
        )
    return arr - clim


def rolling_cumulative_exposure(
    x: np.ndarray, exponent: float = 1.0,
) -> np.ndarray:
    """Running cumulative sum of ``x ** exponent``.

    With ``exponent = 1`` this is the textbook cumulative exposure
    ``C(t) = sum_{tau <= t} X(tau)``. With ``exponent > 1`` this becomes
    the fatigue-style exposure ``D(t) = sum X^kappa`` from the master
    spec. NaN samples are treated as 0.

    Accumulates along the time (last) axis, so each series in a panel
    keeps its own running total.
    """
    arr = _as_series(x)
    powered = np.where(np.isnan(arr), 0.0, arr) ** exponent
    return np.cumsum(powered, axis=-1)
