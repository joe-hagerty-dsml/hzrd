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
