"""Tests for the validation metrics.

There is no scikit-learn here, so these are local implementations and the tests
carry the burden of proving them. Every expected value below is hand-computable
from the definition rather than copied from another library's output.

Tie handling gets the most attention because it is where both metrics were
initially wrong and where this data will actually exercise them: a hazard index
saturates, so tied scores are common, and a tie-naive implementation silently
rewards saturation.
"""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.validation import metrics as M
from hazard_platform.validation import splits as S


@pytest.mark.unit
class TestRocAuc:
    def test_perfect_and_reversed_rankings(self) -> None:
        assert M.roc_auc([0, 0, 1, 1], [1, 2, 3, 4]) == pytest.approx(1.0)
        assert M.roc_auc([0, 0, 1, 1], [4, 3, 2, 1]) == pytest.approx(0.0)

    def test_a_hand_computed_case(self) -> None:
        """y=[0,1,0,1], score=[1,2,3,4]: positives hold ranks 2 and 4, so
        AUC = (2 + 4 - 2*3/2) / (2*2) = 0.75."""
        assert M.roc_auc([0, 1, 0, 1], [1, 2, 3, 4]) == pytest.approx(0.75)

    def test_all_ties_score_exactly_one_half(self) -> None:
        """A score that separates nothing must read as no skill, not as skill.

        Average ranks are what make this true; ranking ties by position would
        give 1.0 or 0.0 depending on input order.
        """
        assert M.roc_auc([0, 1, 0, 1], [2, 2, 2, 2]) == pytest.approx(0.5)

    def test_a_single_class_is_not_measurable(self) -> None:
        """NaN, not 0.5. With no negative there is nothing to separate, and
        0.5 would be indistinguishable from a real no-skill result."""
        assert np.isnan(M.roc_auc([1, 1, 1], [1, 2, 3]))
        assert np.isnan(M.roc_auc([0, 0, 0], [1, 2, 3]))

    def test_non_finite_scores_are_dropped_not_ranked(self) -> None:
        """A NaN score must not be treated as the largest value, which is what
        a naive sort does."""
        assert M.roc_auc([0, 1, 1], [1, 2, np.nan]) == pytest.approx(
            M.roc_auc([0, 1], [1, 2]),
        )

    def test_mismatched_shapes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            M.roc_auc([0, 1], [1, 2, 3])


@pytest.mark.unit
class TestAveragePrecision:
    def test_a_hand_computed_case(self) -> None:
        """y=[1,0,1] ranked descending: positives at positions 1 and 3, so
        AP = (1/1 + 2/3) / 2."""
        assert M.average_precision([1, 0, 1], [3, 2, 1]) == pytest.approx(
            (1.0 + 2.0 / 3.0) / 2.0,
        )

    def test_perfect_separation_is_one(self) -> None:
        assert M.average_precision([1, 1, 0, 0], [4, 3, 2, 1]) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("y", "expected"),
        [([1, 0, 0, 0], 0.25), ([1, 1, 0, 0], 0.50), ([1, 1, 1, 0], 0.75)],
    )
    def test_all_ties_give_the_base_rate(self, y, expected) -> None:
        """The defect this was written after.

        With every score tied there is no ranking, so AP must equal the base
        rate. Stepping row by row instead of by distinct threshold let input
        order decide: one positive listed first scored a perfect 1.0.
        """
        assert M.average_precision(y, [1, 1, 1, 1]) == pytest.approx(expected)

    def test_ties_make_the_result_order_invariant(self) -> None:
        tied = [7.0, 7.0, 7.0, 7.0]
        first = M.average_precision([1, 0, 0, 0], tied)
        last = M.average_precision([0, 0, 0, 1], tied)
        assert first == pytest.approx(last)

    def test_the_no_skill_value_is_the_base_rate(self) -> None:
        """Unlike ROC-AUC, AP's floor moves with the base rate, which is why it
        is the metric to quote for a rare event."""
        y = [1] + [0] * 99
        assert M.average_precision(y, [1.0] * 100) == pytest.approx(M.base_rate(y))

    def test_no_positives_is_not_measurable(self) -> None:
        assert np.isnan(M.average_precision([0, 0, 0], [3, 2, 1]))


@pytest.mark.unit
class TestCalibrationMetrics:
    def test_brier_bounds(self) -> None:
        assert M.brier_score([0, 1], [0.0, 1.0]) == pytest.approx(0.0)
        assert M.brier_score([0, 1], [1.0, 0.0]) == pytest.approx(1.0)
        assert M.brier_score([0, 1], [0.5, 0.5]) == pytest.approx(0.25)

    def test_a_calibrated_forecast_lies_on_the_diagonal(self) -> None:
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 20_000)
        y = rng.uniform(0, 1, 20_000) < p        # correct by construction
        curve = M.reliability_curve(y, p, bins=10)
        finite = np.isfinite(curve["observed_frequency"])
        assert np.allclose(
            curve["observed_frequency"][finite], curve["mean_predicted"][finite],
            atol=0.03,
        )

    def test_empty_bins_are_nan_not_zero(self) -> None:
        """A forecast that never enters a bin has no observed frequency there;
        zero would plot as perfectly-reliable-and-never-wrong."""
        curve = M.reliability_curve([0, 1], [0.05, 0.08], bins=10)
        assert curve["count"][0] == 2
        assert np.isnan(curve["observed_frequency"][5])


@pytest.mark.unit
class TestSkill:
    def test_skill_against_a_baseline(self) -> None:
        assert M.skill(0.8, 0.5) == pytest.approx(0.6)
        assert M.skill(0.5, 0.5) == pytest.approx(0.0)
        assert M.skill(0.2, 0.5) == pytest.approx(-0.6), "worse than baseline"

    def test_an_error_metric_uses_perfect_zero(self) -> None:
        """Brier improves downward, so perfect=0.0 and the sign still works."""
        assert M.skill(0.10, 0.25, perfect=0.0) == pytest.approx(0.6)


@pytest.mark.unit
class TestBlockedSplits:
    def test_every_group_is_held_out_exactly_once(self) -> None:
        groups = ["a", "a", "b", "b", "c"]
        folds = list(S.leave_one_group_out(groups))
        assert [label for label, _, _ in folds] == ["a", "b", "c"]
        for _label, train, test in folds:
            assert not (train & test).any(), "train and test overlap"
            assert (train | test).all(), "a row belongs to neither"

    def test_blocked_scores_are_computed_per_group(self) -> None:
        y = [0, 1, 0, 1]
        score = [1, 2, 1, 2]
        groups = ["x", "x", "y", "y"]
        got = S.blocked_scores(y, score, groups, M.roc_auc)
        assert set(got) == {"x", "y"}
        assert got["x"] == pytest.approx(1.0)

    def test_a_fold_with_no_positive_is_nan_not_a_guess(self) -> None:
        """Averaging a fabricated 0.5 into the result would understate a real
        signal; an unmeasurable fold must say so."""
        got = S.blocked_scores([0, 0, 0, 1], [1, 2, 1, 2], ["x", "x", "y", "y"], M.roc_auc)
        assert np.isnan(got["x"])
        summary = S.summarise(got)
        assert summary["folds"] == 2
        assert summary["folds_measurable"] == 1

    def test_summarise_reports_spread_not_just_a_mean(self) -> None:
        summary = S.summarise({"a": 0.6, "b": 0.8, "c": 0.7})
        assert summary["mean"] == pytest.approx(0.7)
        assert summary["min"] == pytest.approx(0.6)
        assert summary["max"] == pytest.approx(0.8)
        assert summary["std"] > 0
