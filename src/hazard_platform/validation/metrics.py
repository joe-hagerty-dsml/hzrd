"""Scoring for an uncalibrated hazard score against binary outcomes.

Every hazard index here is a domain-relative min-max composite, so it is a
RANKING, not a probability: the same physical conditions map to a different
index value depending on what else was in the run. That dictates which metrics
are meaningful and in what order.

**Discrimination first.** :func:`roc_auc` and :func:`average_precision` are
invariant to any monotone transform of the score, so they are valid on an
uncalibrated index exactly as it is produced. They answer "do higher-ranked
cell-days actually have more events".

**Calibration only after the score is run-invariant.** :func:`brier_score` and
:func:`reliability_curve` compare a *probability* to an outcome frequency, which
is meaningless for a score whose scale shifts between runs. Reference the
normalization to a fixed climatology first, then calibrate, then measure here.

**Always against a baseline.** :func:`skill` exists because a raw AUC of 0.8
says little on its own - a drought index scores well partly by knowing it is
August. The question that matters is whether the composite beats climatology,
persistence, and the single best input variable. An index that cannot is
decoration.

There is no scikit-learn in this environment, so the implementations are local.
They use average ranks for ties, which matters here: a hazard index saturates,
so tied scores are common and a tie-naive AUC silently rewards saturation.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata


def _clean(
    y_true: Iterable, score: Iterable,
) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Coerce to arrays and drop rows where either side is missing."""
    y = np.asarray(list(y_true) if not isinstance(y_true, np.ndarray) else y_true)
    s = np.asarray(
        list(score) if not isinstance(score, np.ndarray) else score, dtype=np.float64,
    )
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: labels {y.shape} vs score {s.shape}")
    y = y.astype(bool)
    keep = np.isfinite(s)
    return y[keep].astype(int), s[keep]


def roc_auc(y_true: Iterable, score: Iterable) -> float:
    """Area under the ROC curve, via the rank (Mann-Whitney U) identity.

    Returns NaN when one class is absent - an AUC needs both a positive and a
    negative to separate, and returning 0.5 there would look like "no skill"
    rather than "not measurable".

    Ties get average ranks, which is the difference between counting a tie as
    half a correct ordering (right) and as a whole one (flattering).
    """
    y, s = _clean(y_true, score)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    rank_sum = float(ranks[y == 1].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y_true: Iterable, score: Iterable) -> float:
    """Average precision - the area under the precision-recall curve.

    Report this alongside :func:`roc_auc` whenever the positive class is rare.
    ROC-AUC is insensitive to the base rate, so for an event occurring in 2 % of
    weeks it can look strong while the top-ranked predictions are still mostly
    wrong; average precision cannot hide that, because its no-skill value IS the
    base rate.
    """
    y, s = _clean(y_true, score)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    tp = np.cumsum(y_sorted)
    seen = np.arange(1, len(y_sorted) + 1)

    # Evaluate ONLY at distinct score thresholds, so every tied row is included
    # together. Stepping row by row instead would let input order decide the
    # answer: with all scores equal and one positive first, that scores a
    # perfect 1.0 when the truth is the base rate.
    last_of_group = np.append(s_sorted[1:] != s_sorted[:-1], True)
    precision = tp[last_of_group] / seen[last_of_group]
    recall = tp[last_of_group] / n_pos
    recall_gain = np.diff(np.concatenate(([0.0], recall)))
    return float((precision * recall_gain).sum())


def base_rate(y_true: Iterable) -> float:
    """Fraction positive - the no-skill value for :func:`average_precision`."""
    y = np.asarray(list(y_true), dtype=bool)
    return float(y.mean()) if y.size else float("nan")


def brier_score(y_true: Iterable, probability: Iterable) -> float:
    """Mean squared error of a PROBABILITY forecast.

    Only meaningful once the score is calibrated; applying it to a min-max
    index measures the arbitrariness of that index's scale as much as anything
    about the model.
    """
    y, p = _clean(y_true, probability)
    if y.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def reliability_curve(
    y_true: Iterable, probability: Iterable, *, bins: int = 10,
) -> dict[str, NDArray[np.float64]]:
    """Observed frequency against predicted probability, per bin.

    A calibrated forecast lies on the diagonal. Bins with no members are
    returned as NaN rather than dropped, so a plot shows where the forecast
    never ventures.
    """
    y, p = _clean(y_true, probability)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    mean_pred = np.full(bins, np.nan)
    observed = np.full(bins, np.nan)
    count = np.zeros(bins)
    for b in range(bins):
        members = idx == b
        count[b] = members.sum()
        if count[b]:
            mean_pred[b] = p[members].mean()
            observed[b] = y[members].mean()
    return {
        "bin_left": edges[:-1], "bin_right": edges[1:],
        "mean_predicted": mean_pred, "observed_frequency": observed,
        "count": count,
    }


def skill(model: float, baseline: float, *, perfect: float = 1.0) -> float:
    """Fractional improvement over a baseline, on the way to ``perfect``.

    ``(model - baseline) / (perfect - baseline)``. Zero means the model matched
    the baseline; negative means it did worse. For AUC pass ``perfect=1.0``; for
    an error measure like Brier pass ``perfect=0.0``, and the sign works out
    because the denominator flips with it.
    """
    denominator = perfect - baseline
    if not np.isfinite(model) or not np.isfinite(baseline) or denominator == 0:
        return float("nan")
    return float((model - baseline) / denominator)
