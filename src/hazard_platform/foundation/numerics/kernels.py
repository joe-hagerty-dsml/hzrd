"""Shared numeric primitives every hazard index is built from.

Before this module existed, ``sigmoid`` was defined in all sixteen hazard
kernel modules and ``min_max_normalize`` in sixteen as well - 32 copies of two
functions. That is what the foundation-first refactor set out to remove, and
what ``tests/integration/test_no_duplicated_logic.py`` now holds the line on.

Two things worth knowing before editing anything here.

**There are two logistic functions on purpose.** The sixteen copies were not
all the same: ten computed ``1 / (1 + exp(-clip(z, +-500)))`` directly, while
six used a two-branch form clipped at +-700 that avoids forming ``exp`` of a
large positive argument. Those are algebraically equal but not bitwise equal -
they apply different floating-point operations in a different order - so
collapsing them into one would have silently moved six hazards' output in the
last bits. Both are kept, each hazard delegates to the one it already used, and
:func:`logistic_stable` documents which is which.

**Min-max normalization is domain-relative.** It rescales against the range
present in the data it is handed, so the same cell scores differently in a
different run, and the result is a ranking rather than a calibrated
probability. Every hazard index in the platform inherits that property from
here.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

#: Below this range, a series is treated as constant. Matches the value the
#: sixteen original copies all used, so behaviour is unchanged.
DEGENERATE_RANGE = 1e-10

#: Constant input normalizes to the midpoint rather than 0 or 1: with no
#: spread there is no basis for calling a cell high or low.
CONSTANT_VALUE = 0.5

#: ``exp`` overflows around 709. The simple logistic clips at 500 and the
#: two-branch one at 700; both are the historical values.
LOGISTIC_CLIP = 500.0
LOGISTIC_STABLE_CLIP = 700.0


def min_max_normalize(
    x: NDArray[np.float64], axis: int | None = None,
) -> NDArray[np.float64]:
    """Min-max normalize, over the whole array or along one axis.

    ``axis=None`` (the default) is the whole-array form the domain-wide
    normalization before a hazard index needs. ``axis=-1`` normalizes each
    series against its own range, which is what an ``(n_cells, n_days)`` panel
    needs so that one cell's extremes cannot move another cell's normalized
    values.

    An all-NaN input returns all-NaN; a constant input returns
    :data:`CONSTANT_VALUE` with NaNs preserved.

    Both paths are bitwise identical per series: min and max are exact
    selections, and the subtract/divide that follow are single IEEE operations.
    """
    if axis is None:
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.full_like(x, np.nan)
        x_min, x_max = np.min(valid), np.max(valid)
        denom = x_max - x_min
        if denom < DEGENERATE_RANGE:
            return np.where(np.isnan(x), np.nan, CONSTANT_VALUE)
        return (x - x_min) / denom

    arr = np.asarray(x, dtype=np.float64)
    nan_mask = np.isnan(arr)
    # min/max over infinities rather than nanmin/nanmax, which warn on
    # all-NaN slices.
    x_min = np.where(nan_mask, np.inf, arr).min(axis=axis, keepdims=True)
    x_max = np.where(nan_mask, -np.inf, arr).max(axis=axis, keepdims=True)
    denom = x_max - x_min
    degenerate = denom < DEGENERATE_RANGE
    scaled = (arr - x_min) / np.where(degenerate, 1.0, denom)
    out = np.where(degenerate, np.where(nan_mask, np.nan, CONSTANT_VALUE), scaled)
    all_nan = nan_mask.all(axis=axis, keepdims=True)
    return np.where(all_nan, np.nan, out)


def logistic(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid ``1 / (1 + exp(-z))``, clipped to +-500.

    The form ten of the sixteen hazards used. Prefer
    :func:`logistic_stable` for new code; this exists so the hazards that
    shipped with it keep their exact output.
    """
    z_clipped = np.clip(z, -LOGISTIC_CLIP, LOGISTIC_CLIP)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def logistic_stable(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Logistic sigmoid evaluated on whichever branch avoids a large ``exp``.

    For ``z >= 0`` this is ``1 / (1 + exp(-z))``; for ``z < 0`` it is
    ``exp(z) / (1 + exp(z))``. Algebraically the same as :func:`logistic` and
    equal to it to within a last-bit rounding, but NOT bitwise equal, which is
    why both survive: six hazards shipped with this one.
    """
    arr = np.asarray(z, dtype=np.float64)
    return np.where(
        arr >= 0,
        1.0 / (1.0 + np.exp(-np.clip(arr, -LOGISTIC_STABLE_CLIP, LOGISTIC_STABLE_CLIP))),
        np.exp(np.clip(arr, -LOGISTIC_STABLE_CLIP, LOGISTIC_STABLE_CLIP))
        / (1.0 + np.exp(np.clip(arr, -LOGISTIC_STABLE_CLIP, LOGISTIC_STABLE_CLIP))),
    )


# ---------------------------------------------------------------------------
# Climatology-referenced normalization
# ---------------------------------------------------------------------------
#: Spread, in climatological standard deviations, that the logistic maps onto
#: most of [0, 1]. At 2.0 a two-sigma anomaly lands near 0.88, which keeps
#: ordinary conditions off the rails and leaves headroom for real extremes.
DEFAULT_ANOMALY_SPREAD = 2.0

#: Guard against dividing by a near-zero climatological standard deviation.
MIN_CLIMATOLOGY_STD = 1e-6


def climatological_normalize(
    x: NDArray[np.float64],
    months: NDArray[np.int_],
    *,
    reference_mean: dict[int, float] | None = None,
    reference_std: dict[int, float] | None = None,
    spread: float = DEFAULT_ANOMALY_SPREAD,
) -> NDArray[np.float64]:
    """Normalize to [0, 1] against a monthly climatology, not against the run.

    Why this exists, and why it is not a cosmetic change from
    :func:`min_max_normalize`. A min and a max are EXTREME ORDER STATISTICS: one
    unusual cell or one unusual day moves them, so every normalized value in the
    run shifts, and the same physical conditions score differently in a
    different run. That is what makes every hazard index in this platform a
    ranking rather than a measurement, and it is what blocks calibration - there
    is no fixed map from index to outcome frequency to fit.

    A mean and a standard deviation are MOMENTS, and if the caller SUPPLIES
    them - ``reference_mean`` and ``reference_std`` keyed by calendar month,
    from a fixed baseline period - the result is EXACTLY run-invariant:
    normalizing a subset returns the same values as normalizing the whole, and
    no outlier anywhere in the data can move any other value.

    Measured, adding one extreme outlier to a 600-sample series and looking at
    how far every OTHER value moves:

        min-max                          0.98   (the scale collapses)
        climatological, supplied ref     0.00   (immune)
        climatological, in-run           0.33

    **The benefit comes almost entirely from supplying a reference.** Computing
    the climatology from the data being normalized is only partly better than a
    min-max - 0.33 against 0.98 on the outlier test, and a mere 0.066 against
    0.076 when comparing a subset with the same rows inside the full run. So
    swapping this function in without also building a fixed baseline buys much
    less than it appears to, and that is stated here because the in-run path is
    the one a caller gets by default.

    The z-score is mapped through a fixed logistic rather than clipped, so the
    output is bounded in [0, 1] without a hard edge, and the mapping itself
    never depends on the data.

    This is the same construction SPEI uses, which is worth noting: when the
    drought composite's weights were fitted against observed onset, the fit
    independently put the most weight on ``spei_long`` - the one term already
    referenced to a climatology rather than to the run.

    With no reference supplied the climatology is computed from ``x`` itself.
    That path exists so the function is usable before a baseline is built, not
    because it is good: see the measured numbers above.
    """
    values = np.asarray(x, dtype=np.float64)
    month_index = np.asarray(months, dtype=np.int_)
    if values.shape != month_index.shape:
        raise ValueError(
            f"shape mismatch: values {values.shape} vs months "
            f"{month_index.shape}",
        )
    if spread <= 0:
        raise ValueError(f"spread must be positive, got {spread}")

    mean_by_month = reference_mean
    std_by_month = reference_std
    if mean_by_month is None or std_by_month is None:
        mean_by_month, std_by_month = monthly_moments(values, month_index)

    centre = np.array(
        [mean_by_month.get(int(m), np.nan) for m in month_index.ravel()],
    ).reshape(values.shape)
    deviation = np.array(
        [std_by_month.get(int(m), np.nan) for m in month_index.ravel()],
    ).reshape(values.shape)
    deviation = np.where(
        np.isfinite(deviation) & (deviation > MIN_CLIMATOLOGY_STD),
        deviation, np.nan,
    )
    z = (values - centre) / deviation
    out = 1.0 / (1.0 + np.exp(-z / spread))
    # A month with no usable climatology has no anomaly to report. Returning
    # CONSTANT_VALUE would assert "average", which is a claim the data does not
    # support; NaN says the term is unavailable, as the composite expects.
    return np.where(np.isfinite(z), out, np.nan)


def monthly_moments(
    x: NDArray[np.float64], months: NDArray[np.int_],
) -> tuple[dict[int, float], dict[int, float]]:
    """Per-calendar-month mean and standard deviation, ignoring NaNs.

    Separated out so a caller can compute a reference once over a long baseline
    and hand it to :func:`climatological_normalize` for every later run, which
    is what makes the normalization exactly run-invariant.
    """
    values = np.asarray(x, dtype=np.float64).ravel()
    month_index = np.asarray(months, dtype=np.int_).ravel()
    mean_by_month: dict[int, float] = {}
    std_by_month: dict[int, float] = {}
    for month in np.unique(month_index):
        selected = values[month_index == month]
        usable = selected[np.isfinite(selected)]
        if usable.size == 0:
            continue
        mean_by_month[int(month)] = float(usable.mean())
        std_by_month[int(month)] = float(usable.std(ddof=0))
    return mean_by_month, std_by_month
