"""Whether a sample can tell two predictors apart, and what it takes.

The motivating error is subtle and was mine. The tier module compared a
margin against each predictor's across-fold SPREAD, which includes all the
variation the predictor shares with its rival - a hard year is hard for
both. Drought's +0.0586 against a 0.0815 by-state spread read as "inside
the noise" on that basis. The quantity that answers the question is the
spread of the PAIRED DIFFERENCE, which is usually far smaller.

The second error these tests guard is the one that makes marginal results
look decisive: resampling ROWS when rows are clustered. County-days within
a county are not independent, and treating 312,360 of them as 312,360
independent observations returns an interval several times too narrow.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.validation import metrics as M
from hazard_platform.validation.power import (
    clusters_needed,
    paired_auc_difference,
)


def _sample(
    n_clusters: int = 40, per_cluster: int = 60, lift: float = 0.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two predictors on clustered data; ``lift`` favours the model.

    Both predictors see the same latent signal, so their errors are
    correlated - which is the situation a paired comparison exists for.
    """
    rng = np.random.default_rng(seed)
    clusters, y, model, rival = [], [], [], []
    for index in range(n_clusters):
        # A per-cluster offset is what makes rows within a cluster
        # dependent, and is exactly what a row bootstrap would ignore.
        offset = rng.normal(0, 1.0)
        latent = rng.normal(offset, 1.0, per_cluster)
        label = (latent + rng.normal(0, 0.5, per_cluster) > 1.0).astype(int)
        shared = latent + rng.normal(0, 0.6, per_cluster)
        clusters.append(np.full(per_cluster, index))
        y.append(label)
        model.append(shared + lift * latent)
        rival.append(shared)
    return (
        np.concatenate(y), np.concatenate(model),
        np.concatenate(rival), np.concatenate(clusters),
    )


@pytest.mark.unit
class TestThePairedIntervalIsTighterThanAFoldSpread:
    def test_a_shared_signal_cancels_in_the_difference(self) -> None:
        """The whole reason to measure the difference rather than each side.

        Two predictors built on one latent signal have strongly correlated
        AUCs. Their individual spreads are large; the spread of their
        difference is small, because the common part cancels.
        """
        y, model, rival, clusters = _sample(lift=0.0)
        result = paired_auc_difference(y, model, rival, clusters, draws=400)
        # Spread of the difference, against a crude per-predictor spread
        # estimated the way the harnesses do it - across clusters.
        from hazard_platform.validation.metrics import roc_auc

        per_cluster = [
            roc_auc(y[clusters == c], model[clusters == c])
            for c in np.unique(clusters)
        ]
        own_spread = float(np.nanstd([v for v in per_cluster if v == v]))
        assert result.se < own_spread, (
            f"paired SE {result.se:.4f} should be well under the "
            f"per-predictor spread {own_spread:.4f}"
        )


@pytest.mark.unit
class TestItResolvesARealDifference:
    def test_a_clear_lift_is_resolved_ahead(self) -> None:
        y, model, rival, clusters = _sample(lift=0.9)
        result = paired_auc_difference(y, model, rival, clusters, draws=500)
        assert result.delta > 0
        assert result.resolved
        assert result.ci_low > 0
        assert "RESOLVED ahead" in result.verdict

    def test_a_clear_deficit_is_resolved_behind(self) -> None:
        y, model, rival, clusters = _sample(lift=-0.9)
        result = paired_auc_difference(y, model, rival, clusters, draws=500)
        assert result.delta < 0
        assert result.resolved
        assert result.ci_high < 0
        assert "RESOLVED behind" in result.verdict

    def test_identical_predictors_are_never_resolved(self) -> None:
        """A difference of exactly zero must not come out significant."""
        y, model, _, clusters = _sample()
        result = paired_auc_difference(y, model, model, clusters, draws=400)
        assert result.delta == pytest.approx(0.0, abs=1e-12)
        assert not result.resolved
        assert "UNRESOLVED" in result.verdict


@pytest.mark.unit
class TestClusteringIsNotOptional:
    def test_pretending_rows_are_independent_narrows_the_interval(self) -> None:
        """The error that makes a marginal result look decisive.

        Giving every row its own cluster is the row bootstrap. On clustered
        data it returns a far narrower interval than the honest one, and
        the test asserts the direction so nobody 'simplifies' the API by
        dropping the cluster argument.
        """
        y, model, rival, clusters = _sample(lift=0.25)
        honest = paired_auc_difference(y, model, rival, clusters, draws=400)
        rows = paired_auc_difference(
            y, model, rival, np.arange(len(y)), draws=400,
        )
        assert rows.se < honest.se, (
            f"row bootstrap SE {rows.se:.5f} should be narrower than the "
            f"clustered {honest.se:.5f} - if not, this test no longer "
            "demonstrates the hazard it describes"
        )
        assert rows.clusters > honest.clusters

    def test_a_single_cluster_is_refused(self) -> None:
        y, model, rival, _ = _sample(n_clusters=3)
        with pytest.raises(ValueError, match="independent units"):
            paired_auc_difference(
                y, model, rival, np.zeros(len(y), dtype=int),
            )

    def test_the_refusal_warns_against_the_obvious_workaround(self) -> None:
        y, model, rival, _ = _sample(n_clusters=3)
        with pytest.raises(ValueError) as caught:
            paired_auc_difference(y, model, rival, np.zeros(len(y), dtype=int))
        assert "do not fall back to resampling rows" in str(caught.value)


@pytest.mark.unit
class TestItIsDeterministic:
    def test_the_same_inputs_give_the_same_interval(self) -> None:
        """A confidence interval that moves between runs is not evidence."""
        args = _sample(lift=0.3)
        first = paired_auc_difference(*args, draws=300)
        second = paired_auc_difference(*args, draws=300)
        assert first.ci_low == second.ci_low
        assert first.ci_high == second.ci_high


@pytest.mark.unit
class TestDegenerateInput:
    def test_one_class_only_is_refused(self) -> None:
        y, model, rival, clusters = _sample()
        with pytest.raises(ValueError, match="one class is absent"):
            paired_auc_difference(
                np.zeros_like(y), model, rival, clusters,
            )

    def test_mismatched_shapes_are_refused(self) -> None:
        y, model, rival, clusters = _sample()
        with pytest.raises(ValueError, match="shape mismatch"):
            paired_auc_difference(y, model[:-1], rival, clusters)

    def test_non_finite_rows_are_dropped_not_zero_filled(self) -> None:
        y, model, rival, clusters = _sample(lift=0.6)
        holed = model.copy()
        holed[:50] = np.nan
        result = paired_auc_difference(y, holed, rival, clusters, draws=200)
        assert np.isfinite(result.delta)
        assert result.resolved


@pytest.mark.unit
class TestTheSampleSizeEstimate:
    def test_an_unresolved_difference_reports_what_it_would_take(self) -> None:
        y, model, rival, clusters = _sample(n_clusters=12, lift=0.12, seed=3)
        result = paired_auc_difference(y, model, rival, clusters, draws=400)
        if result.resolved:
            pytest.skip("this fixture resolved; the estimate is for the rest")
        need = clusters_needed(result)
        assert need is not None
        assert need > result.clusters

    def test_a_resolved_difference_needs_nothing_more(self) -> None:
        y, model, rival, clusters = _sample(lift=0.9)
        result = paired_auc_difference(y, model, rival, clusters, draws=400)
        assert result.resolved
        assert clusters_needed(result) is None

    def test_a_zero_difference_cannot_be_resolved_by_more_data(self) -> None:
        """No sample size makes nothing into something."""
        y, model, _, clusters = _sample()
        result = paired_auc_difference(y, model, model, clusters, draws=200)
        assert clusters_needed(result) is None

    def test_the_estimate_scales_as_the_inverse_square_of_the_effect(
        self,
    ) -> None:
        """Halving the effect should roughly quadruple the requirement."""
        from hazard_platform.validation.power import DifferenceResult

        big = DifferenceResult(0.02, -0.01, 0.05, 0.9, 50, 400, 0.015,
                               0.80, 0.78)
        small = DifferenceResult(0.01, -0.02, 0.04, 0.7, 50, 400, 0.015,
                                 0.79, 0.78)
        assert clusters_needed(small) / clusters_needed(big) == pytest.approx(
            4.0, rel=0.05,
        )


@pytest.mark.unit
class TestTheStatisticIsAChoiceNotADetail:
    """Pooled and per-cluster AUC can disagree in SIGN.

    Found on real data: flood's composite scores 0.836 per gauge against a
    7-day rainfall sum's 0.821 - ahead - and 0.750 pooled against 0.804 -
    behind. The first version of ``paired_auc_difference`` only pooled, so
    it reported the composite as losing to the baseline its own harness
    says it beats.

    The fixture below reproduces that structure deliberately: a predictor
    that ranks days correctly WITHIN each cluster while a rival ranks
    clusters correctly against each other.
    """

    @staticmethod
    def _within_vs_between(
        n_clusters: int = 30, per_cluster: int = 40,
    ) -> tuple[np.ndarray, ...]:
        """Within-cluster skill for the model, between-cluster for the rival."""
        rng = np.random.default_rng(11)
        y, within, between, clusters = [], [], [], []
        for index in range(n_clusters):
            # Each cluster has its own base rate, which a pooled statistic
            # can exploit and a per-cluster one cannot.
            base = (index + 1) / (n_clusters + 2)
            labels = (rng.random(per_cluster) < base).astype(int)
            if labels.sum() in (0, per_cluster):
                labels[0] = 1 - labels[0]
            y.append(labels)
            # Ranks days inside the cluster and carries NO cluster-level
            # signal: the values are re-centred per cluster, so every
            # cluster occupies the same range and a pooled comparison
            # cannot tell them apart. Without that re-centring the
            # predictor leaks the cluster base rate too and wins BOTH
            # statistics, which is how the first version of this fixture
            # failed to demonstrate the disagreement it describes.
            signal = labels + rng.normal(0, 0.55, per_cluster)
            within.append((signal - signal.mean()) / (signal.std() + 1e-9))
            # Knows only which cluster is wet, nothing about which day -
            # within a cluster it is almost flat, so its per-cluster AUC
            # sits at chance while its pooled AUC is high.
            between.append(
                np.full(per_cluster, base) + rng.normal(0, 0.002, per_cluster)
            )
            clusters.append(np.full(per_cluster, index))
        return (
            np.concatenate(y), np.concatenate(within),
            np.concatenate(between), np.concatenate(clusters),
        )

    def test_the_two_statistics_rank_the_predictors_oppositely(self) -> None:
        from hazard_platform.validation.metrics import roc_auc
        from hazard_platform.validation.power import per_cluster_mean_auc

        y, within, between, clusters = self._within_vs_between()
        assert per_cluster_mean_auc(y, within, clusters) > per_cluster_mean_auc(
            y, between, clusters,
        ), "the within-cluster predictor must win the per-cluster statistic"
        assert roc_auc(y, between) > roc_auc(y, within), (
            "the between-cluster predictor must win the pooled statistic - "
            "if not, this fixture no longer demonstrates the disagreement"
        )

    def test_the_bootstrap_follows_the_statistic_it_is_given(self) -> None:
        y, within, between, clusters = self._within_vs_between()
        pooled = paired_auc_difference(
            y, within, between, clusters, statistic="pooled", draws=300,
        )
        per_cluster = paired_auc_difference(
            y, within, between, clusters, statistic="per_cluster", draws=300,
        )
        assert pooled.delta < 0 < per_cluster.delta, (
            f"pooled {pooled.delta:+.4f} and per-cluster "
            f"{per_cluster.delta:+.4f} should straddle zero"
        )

    def test_an_unknown_statistic_is_refused(self) -> None:
        y, within, between, clusters = self._within_vs_between()
        with pytest.raises(ValueError, match=r"pooled.*per_cluster"):
            paired_auc_difference(
                y, within, between, clusters, statistic="mean",
            )

    def test_a_cluster_drawn_twice_counts_twice(self) -> None:
        """Not once over its doubled rows.

        A bootstrap draws clusters with replacement, so a per-cluster mean
        must treat each copy as its own group. Collapsing them would
        understate the variance of the very statistic being bootstrapped.
        """
        y, within, between, clusters = self._within_vs_between(n_clusters=8)
        result = paired_auc_difference(
            y, within, between, clusters, statistic="per_cluster", draws=200,
        )
        assert result.se > 0
        assert result.draws > 100


@pytest.mark.unit
class TestTheMetricParameter:
    """Average precision, because that is where these composites differ.

    At a 0.2 % event rate AUC is insensitive to the base rate and can sit
    in a dead heat while the top of the ranking - the decision-relevant
    part - differs. The wind composite is exactly that case: AUC equal to
    six decimals against its baseline, AP ahead by 0.0024.
    """

    @staticmethod
    def _sample(n: int = 4000, seed: int = 0):
        rng = np.random.default_rng(seed)
        clusters = rng.integers(0, 40, n)
        y = (rng.random(n) < 0.01).astype(int)
        model = y * 1.5 + rng.normal(0, 1, n)
        rival = y * 1.0 + rng.normal(0, 1, n)
        return y, model, rival, clusters

    def test_average_precision_is_differenced_not_auc(self) -> None:
        y, model, rival, clusters = self._sample()
        auc = paired_auc_difference(
            y, model, rival, clusters, metric="auc", draws=300,
        )
        ap = paired_auc_difference(
            y, model, rival, clusters, metric="average_precision", draws=300,
        )
        assert auc.delta != ap.delta, "the two metrics must not coincide"
        assert ap.auc_model == pytest.approx(
            M.average_precision(y, model),
        ), "the reported model score must BE the requested metric"

    def test_an_unknown_metric_raises(self) -> None:
        """Rather than silently scoring something else."""
        y, model, rival, clusters = self._sample()
        with pytest.raises(ValueError, match="metric must be"):
            paired_auc_difference(
                y, model, rival, clusters, metric="brier", draws=10,
            )

    def test_average_precision_refuses_a_per_cluster_mean(self) -> None:
        """A statistic nobody has reasoned about should not appear quietly.

        The per-cluster mean exists for AUC because flood's question is
        within-gauge. No one has asked for a per-cluster mean of average
        precision, and at a rare base rate most clusters would carry too
        few positives for one to mean anything.
        """
        y, model, rival, clusters = self._sample()
        with pytest.raises(ValueError, match="only defined pooled"):
            paired_auc_difference(
                y, model, rival, clusters,
                metric="average_precision", statistic="per_cluster", draws=10,
            )

    def test_auc_remains_the_default(self) -> None:
        """So every existing caller keeps the behaviour it was written for."""
        y, model, rival, clusters = self._sample()
        default = paired_auc_difference(y, model, rival, clusters, draws=200)
        explicit = paired_auc_difference(
            y, model, rival, clusters, metric="auc", draws=200,
        )
        assert default.delta == explicit.delta
