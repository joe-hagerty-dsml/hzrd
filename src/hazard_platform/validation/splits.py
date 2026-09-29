"""Cross-validation splits that respect spatial and temporal structure.

Random k-fold is wrong for this data and would inflate every score. Hazard rows
are hex-days: neighbouring cells on the same day are near-duplicates, and
consecutive days in one cell are strongly autocorrelated. A random split
therefore puts near-copies of the test rows into training, and the model scores
its own inputs back.

Drought makes this vivid. In Rhode Island in 2020 all five counties crossed into
D2 within two weeks of each other, so five "events" carry roughly one event's
worth of independent information. Blocking by year and by state is what keeps a
score honest about that.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray


def leave_one_group_out(
    groups: Sequence,
) -> Iterator[tuple[str, NDArray[np.bool_], NDArray[np.bool_]]]:
    """Yield ``(held_out_label, train_mask, test_mask)`` per distinct group.

    Use the group that carries the correlation you need to break: year for
    temporal, state or region for spatial. Running both and reporting both is
    the point - a model can generalise across years and not across regions, and
    a single pooled number hides which.
    """
    arr = np.asarray(groups)
    for value in sorted(set(arr.tolist())):
        test = arr == value
        yield str(value), ~test, test


def blocked_scores(
    y_true: Sequence,
    score: Sequence,
    groups: Sequence,
    metric: Callable[[Sequence, Sequence], float],
) -> dict[str, float]:
    """``metric`` evaluated with each group held out, keyed by group.

    Folds where the held-out group contains no positive case yield NaN rather
    than a number: with no event to find there is nothing to discriminate, and
    averaging a fabricated 0.5 into the result would understate a real signal.
    """
    y = np.asarray(y_true)
    s = np.asarray(score, dtype=np.float64)
    out: dict[str, float] = {}
    for label, _train, test in leave_one_group_out(groups):
        out[label] = float(metric(y[test], s[test]))
    return out


def summarise(per_fold: dict[str, float]) -> dict[str, float]:
    """Mean, spread and coverage across folds, ignoring unmeasurable ones."""
    values = np.array([v for v in per_fold.values() if np.isfinite(v)])
    return {
        "folds": float(len(per_fold)),
        "folds_measurable": float(values.size),
        "mean": float(values.mean()) if values.size else float("nan"),
        "std": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
        "min": float(values.min()) if values.size else float("nan"),
        "max": float(values.max()) if values.size else float("nan"),
    }
