"""Can this sample tell two predictors apart? And if not, how much would.

Why a fold spread is the wrong statistic for that question
---------------------------------------------------------
Every harness here reports the across-fold spread of each predictor's AUC,
and the tier module compared a margin against it. That is too conservative,
and in a specific way: the spread of one predictor's AUC includes all the
variation it SHARES with its rival. A hard year is hard for both; a wet
state is wet for both. Drought's +0.0586 margin against a 0.0815 by-state
spread read as "inside the noise" when most of that 0.0815 is common to the
baseline and cancels in the difference.

The quantity that answers "can these be told apart" is the spread of the
PAIRED DIFFERENCE, measured on the same rows. It is usually far smaller.

Why the bootstrap is clustered
------------------------------
County-days within a county are not independent - a county that floods
often floods for a week. Resampling ROWS would treat 312,360 county-days as
312,360 independent observations and return an interval several times too
narrow, which is the error that makes a marginal result look decisive. So
the resampling unit is the CLUSTER (a county, or a state when that is the
blocking unit of the claim), and the interval widens honestly to reflect
how many independent units there actually are.

This follows the pattern tropical_cyclone's harness already used - the only
one here that bootstrapped a confidence interval on a difference rather
than quoting a spread - and generalises it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from hazard_platform.validation.metrics import roc_auc

logger = logging.getLogger(__name__)

__all__ = [
    "DifferenceResult",
    "clusters_needed",
    "paired_auc_difference",
]


@dataclass(frozen=True)
class DifferenceResult:
    """A paired comparison and whether this sample resolves it."""

    delta: float
    ci_low: float
    ci_high: float
    #: Fraction of resamples in which the model led. Not a p-value, and
    #: reported as what it is.
    p_model_leads: float
    clusters: int
    draws: int
    #: Standard deviation of the bootstrapped difference.
    se: float
    auc_model: float
    auc_rival: float

    @property
    def resolved(self) -> bool:
        """True when the interval excludes zero in either direction."""
        return not (self.ci_low <= 0.0 <= self.ci_high)

    @property
    def verdict(self) -> str:
        """One line, phrased so it cannot be quoted as more than it is."""
        if not self.resolved:
            return (
                f"UNRESOLVED: delta {self.delta:+.4f}, 95% CI "
                f"[{self.ci_low:+.4f}, {self.ci_high:+.4f}] spans zero on "
                f"{self.clusters} clusters"
            )
        direction = "ahead" if self.delta > 0 else "behind"
        return (
            f"RESOLVED {direction}: delta {self.delta:+.4f}, 95% CI "
            f"[{self.ci_low:+.4f}, {self.ci_high:+.4f}] on "
            f"{self.clusters} clusters"
        )


def paired_auc_difference(
    y_true: np.ndarray,
    model: np.ndarray,
    rival: np.ndarray,
    clusters: np.ndarray,
    *,
    draws: int = 2000,
    seed: int = 20261021,
    alpha: float = 0.05,
) -> DifferenceResult:
    """Cluster-bootstrapped confidence interval on ``AUC(model) - AUC(rival)``.

    Both predictors are scored on the SAME resampled rows every draw, which
    is what makes the comparison paired and the interval tight enough to be
    informative.

    Args:
        y_true: Binary outcome.
        model: The predictor under test.
        rival: The predictor it has to beat.
        clusters: Independent unit each row belongs to - a county or a
            state. Resampling happens over these, not over rows.
        draws: Bootstrap resamples.
        seed: Fixed, because a confidence interval that moves between runs
            is not evidence.
        alpha: Two-sided level; 0.05 gives a 95% interval.

    Raises:
        ValueError: On shape mismatch, or when a class or cluster is absent.
    """
    y = np.asarray(y_true)
    a = np.asarray(model, dtype=np.float64)
    b = np.asarray(rival, dtype=np.float64)
    g = np.asarray(clusters)
    if not (y.shape == a.shape == b.shape == g.shape):
        raise ValueError(
            f"shape mismatch: y {y.shape}, model {a.shape}, "
            f"rival {b.shape}, clusters {g.shape}"
        )
    usable = np.isfinite(a) & np.isfinite(b)
    y, a, b, g = y[usable], a[usable], b[usable], g[usable]
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("one class is absent; an AUC is not measurable")

    unique = np.unique(g)
    if len(unique) < 2:
        raise ValueError(
            f"only {len(unique)} cluster(s); a clustered bootstrap needs "
            "several independent units. Pass a finer blocking variable, and "
            "do not fall back to resampling rows - that returns an interval "
            "several times too narrow."
        )
    # Row positions per cluster, so a draw is a concatenation not a mask.
    positions = {key: np.flatnonzero(g == key) for key in unique}

    observed = roc_auc(y, a) - roc_auc(y, b)
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    degenerate = 0
    for _ in range(draws):
        picked = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([positions[key] for key in picked])
        y_boot = y[index]
        if y_boot.sum() == 0 or y_boot.sum() == len(y_boot):
            # A draw that happens to contain one class cannot produce an
            # AUC. Skipped and counted, never silently treated as zero.
            degenerate += 1
            continue
        deltas.append(roc_auc(y_boot, a[index]) - roc_auc(y_boot, b[index]))
    if degenerate:
        logger.info(
            "power: %d of %d draws contained a single class and were skipped",
            degenerate, draws,
        )
    if len(deltas) < draws // 2:
        raise ValueError(
            f"only {len(deltas)} of {draws} draws were measurable - the "
            "positive class is too rare for a clustered bootstrap at this "
            "cluster count. Widen the footprint rather than reading the "
            "interval."
        )
    spread = np.asarray(deltas, dtype=np.float64)
    low, high = np.quantile(spread, [alpha / 2.0, 1.0 - alpha / 2.0])
    return DifferenceResult(
        delta=float(observed),
        ci_low=float(low),
        ci_high=float(high),
        p_model_leads=float((spread > 0).mean()),
        clusters=len(unique),
        draws=len(spread),
        se=float(spread.std(ddof=1)),
        auc_model=float(roc_auc(y, a)),
        auc_rival=float(roc_auc(y, b)),
    )


def clusters_needed(
    result: DifferenceResult, *, target_power: float = 0.80,
) -> int | None:
    """Clusters required to resolve a difference of the size observed.

    The standard error of a clustered statistic shrinks as ``1/sqrt(n)``,
    so to make a two-sided 95% interval exclude zero with ``target_power``
    the standard error has to fall to ``|delta| / (z_alpha + z_power)``.

    Returns ``None`` when the observed difference is zero or the interval
    already excludes zero - in the first case no sample size helps, and in
    the second the question is already answered.

    This is an ESTIMATE built on the observed effect size, which is itself
    uncertain. Treat it as the order of magnitude of the gap between what
    the sample can see and what the claim needs, not as a procurement
    figure.
    """
    if result.delta == 0.0 or result.se == 0.0:
        return None
    if result.resolved:
        return None
    z_alpha, z_power = 1.959964, 0.841621  # two-sided 95%, 80% power
    required_se = abs(result.delta) / (z_alpha + z_power)
    factor = (result.se / required_se) ** 2
    return int(np.ceil(result.clusters * factor))
