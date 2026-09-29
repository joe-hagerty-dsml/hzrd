"""Fitting hazard-composite weights against observed outcomes.

Every hazard index here is a weighted sum of normalized terms pushed through a
logistic: ``H = sigmoid(scale * (sum_i w_i x_i - center))``, with the weights
renormalized to sum to one. Those weights were all hand-chosen, and the drought
validation showed what that costs: fitting them raised out-of-fold AUC from
0.753 to 0.818 and halved the fold spread.

This module fits the SHIPPED functional form rather than a generic classifier,
which matters for two reasons. The fitted numbers drop straight into the model's
config instead of needing translation. And the constraints come for free: weights
must be non-negative and sum to one, because every term is defined so that more
of it means more hazard - an unconstrained fit will happily hand a component a
negative weight, which reads as "more dryness means less drought" and will
generalise badly however good the in-sample number looks.

The methodological trap this module exists to avoid
---------------------------------------------------
**Do not pool out-of-fold scores and score them together.** Each fold's fit has
its own intercept and its own standardisation, so a row from a high-intercept
fold outranks a row from a low one regardless of merit. Pooling cost 0.07 AUC on
the very first ice measurement taken here, and it looks like a model weakness
rather than a scoring bug: the same single feature scored 0.934 pooled and 0.863
"out-of-fold", when for one feature a fitted logistic is a monotone transform and
the two must be identical.

:func:`blocked_fit` therefore scores WITHIN each held-out fold and averages, the
same way the raw predictors are scored elsewhere, so a fitted model and a raw
feature are directly comparable.

Sample size is the other constraint, and it is binding. Drought has 169 events
for five weights and gains from fitting; ice has 63 for the same and LOSES,
scoring worse than its own best single input. :func:`blocked_fit` reports the
fold spread so that case is visible rather than averaged away, and
:func:`weight_stability` reports how far each weight moves between folds - a
weight that swings is fitted to the folds, not to the physics, and should not
ship however good the mean looks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize

from hazard_platform.validation.metrics import average_precision, roc_auc

#: Ridge strength on the softmax logits, to keep the simplex fit away from
#: corners - a weight of exactly 1.0 on one term with 63 events is overfitting
#: wearing a physical-looking hat.
#:
#: This has to be SMALL, and the reason is easy to get wrong: the objective is a
#: mean log loss, and for a rare event that number is tiny (drought onset at a
#: 0.87 % base rate gives a loss around 0.05). A ridge of 0.05 is then the same
#: order as the entire loss and simply crushes every logit to zero, returning
#: uniform weights that look like a considered answer. Measured on drought, 0.05
#: returned 0.200/0.203/0.200/0.197/0.200 - the untouched starting point - while
#: 5e-4 found spei_long at 0.39. Anything at or below 1e-3 lets the fit explore;
#: choose it by out-of-fold AUC, never by in-sample fit.
DEFAULT_RIDGE = 5e-4


@dataclass
class CompositeFit:
    """Fitted weights for a hazard composite, in the config's own terms."""

    features: tuple[str, ...]
    weights: NDArray[np.float64]
    scale: float
    center: float

    def as_config(self) -> dict[str, float]:
        """Weights keyed by feature name, summing to one."""
        return dict(zip(self.features, self.weights.tolist(), strict=True))

    def score(self, frame: pd.DataFrame) -> NDArray[np.float64]:
        """The composite this fit describes, evaluated on ``frame``."""
        matrix = _matrix(frame, self.features)
        z = matrix @ self.weights
        return 1.0 / (1.0 + np.exp(-self.scale * (z - self.center)))


@dataclass
class BlockedResult:
    """Per-fold scores for a fitted composite and the folds it was fitted on."""

    auc_mean: float
    auc_std: float
    ap_mean: float
    folds_measurable: int
    per_fold_auc: dict[str, float] = field(default_factory=dict)
    fold_weights: dict[str, dict[str, float]] = field(default_factory=dict)


def _matrix(frame: pd.DataFrame, features: Sequence[str]) -> NDArray[np.float64]:
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise KeyError(f"features absent from the frame: {missing}")
    values = frame[list(features)].to_numpy(dtype=np.float64)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - logits.max()
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum()


def fit_composite(
    frame: pd.DataFrame,
    features: Sequence[str],
    label: str,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> CompositeFit:
    """Fit simplex weights, scale and centre by minimising log loss.

    The weights are parameterised as a softmax over free logits, which enforces
    non-negativity and the sum-to-one constraint without a constrained solver
    and without the fit being able to escape to a physically meaningless
    corner of the space.
    """
    matrix = _matrix(frame, features)
    target = frame[label].to_numpy(dtype=np.float64)
    n_features = matrix.shape[1]
    if target.sum() == 0:
        raise ValueError("cannot fit a composite with no positive cases")

    def objective(params: NDArray[np.float64]) -> float:
        weights = _softmax(params[:n_features])
        scale, center = params[n_features], params[n_features + 1]
        z = scale * (matrix @ weights - center)
        loss = np.logaddexp(0.0, -z) * target + np.logaddexp(0.0, z) * (1 - target)
        return float(loss.mean() + ridge * np.sum(params[:n_features] ** 2))

    start = np.concatenate([np.zeros(n_features), [6.0, 0.5]])
    found = minimize(objective, start, method="L-BFGS-B")
    return CompositeFit(
        features=tuple(features),
        weights=_softmax(found.x[:n_features]),
        scale=float(found.x[n_features]),
        center=float(found.x[n_features + 1]),
    )


def blocked_fit(
    frame: pd.DataFrame,
    features: Sequence[str],
    label: str,
    group: str,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> BlockedResult:
    """Fit with each group held out, scoring WITHIN the held-out fold.

    Scoring within the fold rather than on pooled out-of-fold scores is the
    whole point; see the module docstring. Folds with no positive case in
    either the training or the held-out part are skipped rather than counted as
    chance, because there is nothing there to discriminate.
    """
    groups = frame[group].to_numpy()
    per_fold: dict[str, float] = {}
    per_fold_ap: dict[str, float] = {}
    weights: dict[str, dict[str, float]] = {}
    for value in sorted(set(groups.tolist())):
        held = groups == value
        train = frame[~held]
        test = frame[held]
        if train[label].sum() == 0 or test[label].sum() == 0:
            continue
        fit = fit_composite(train, features, label, ridge=ridge)
        scored = fit.score(test)
        per_fold[str(value)] = roc_auc(test[label], scored)
        per_fold_ap[str(value)] = average_precision(test[label], scored)
        weights[str(value)] = fit.as_config()

    measurable = np.array([v for v in per_fold.values() if np.isfinite(v)])
    aps = np.array([v for v in per_fold_ap.values() if np.isfinite(v)])
    return BlockedResult(
        auc_mean=float(measurable.mean()) if measurable.size else float("nan"),
        auc_std=(
            float(measurable.std(ddof=1)) if measurable.size > 1 else float("nan")
        ),
        ap_mean=float(aps.mean()) if aps.size else float("nan"),
        folds_measurable=int(measurable.size),
        per_fold_auc=per_fold,
        fold_weights=weights,
    )


def weight_stability(result: BlockedResult) -> pd.DataFrame:
    """How much each weight moves between folds.

    A weight that swings across folds is being fitted to those folds, not to
    the physics, and should not be shipped however good the mean AUC looks.
    """
    if not result.fold_weights:
        return pd.DataFrame()
    frame = pd.DataFrame(result.fold_weights).T
    return pd.DataFrame({
        "mean": frame.mean(),
        "std": frame.std(ddof=1),
        "min": frame.min(),
        "max": frame.max(),
        "spread": frame.max() - frame.min(),
    }).sort_values("mean", ascending=False)
