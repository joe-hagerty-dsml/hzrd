"""Tests for fitting hazard-composite weights against outcomes.

Two failures are encoded here because both happened while this module was
written and both produce a plausible-looking wrong answer rather than an error:
a mis-scaled ridge that silently returns uniform weights, and pooling
out-of-fold scores across folds whose intercepts differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.validation import fitting as F
from hazard_platform.validation import metrics as M


def _synthetic(n: int = 4000, seed: int = 5) -> pd.DataFrame:
    """Three components where the FIRST carries almost all the signal."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 1, n)
    b = rng.uniform(0, 1, n)
    c = rng.uniform(0, 1, n)
    logit = 6.0 * (0.8 * a + 0.1 * b + 0.1 * c - 0.7)
    y = rng.uniform(0, 1, n) < 1.0 / (1.0 + np.exp(-logit))
    return pd.DataFrame({
        "a": a, "b": b, "c": c, "y": y,
        "fold": rng.integers(0, 5, n),
    })


@pytest.mark.unit
class TestFitComposite:
    def test_weights_are_non_negative_and_sum_to_one(self) -> None:
        """The config's own semantics, enforced by the softmax parameterisation.

        An unconstrained fit will hand a component a negative weight, which
        reads as "more dryness means less drought" and generalises badly however
        good the in-sample number looks.
        """
        fit = F.fit_composite(_synthetic(), ["a", "b", "c"], "y")
        assert (fit.weights >= 0).all()
        assert fit.weights.sum() == pytest.approx(1.0)

    def test_it_recovers_which_component_carries_the_signal(self) -> None:
        fit = F.fit_composite(_synthetic(), ["a", "b", "c"], "y", ridge=1e-4)
        weights = fit.as_config()
        assert weights["a"] > weights["b"]
        assert weights["a"] > weights["c"]
        assert weights["a"] > 0.5, f"signal component only got {weights['a']:.2f}"

    def test_the_fitted_score_discriminates(self) -> None:
        frame = _synthetic()
        fit = F.fit_composite(frame, ["a", "b", "c"], "y", ridge=1e-4)
        assert M.roc_auc(frame["y"], fit.score(frame)) > 0.75

    def test_no_positive_cases_is_refused(self) -> None:
        frame = _synthetic()
        frame["y"] = False
        with pytest.raises(ValueError, match="no positive cases"):
            F.fit_composite(frame, ["a", "b", "c"], "y")

    def test_absent_features_are_named(self) -> None:
        with pytest.raises(KeyError, match="absent from the frame"):
            F.fit_composite(_synthetic(), ["a", "nope"], "y")

    def test_as_config_keys_by_feature_name(self) -> None:
        fit = F.fit_composite(_synthetic(), ["a", "b", "c"], "y")
        assert set(fit.as_config()) == {"a", "b", "c"}


@pytest.mark.unit
class TestTheRidgeTrap:
    """A mis-scaled ridge returns uniform weights that look considered.

    The objective is a MEAN log loss, which for a rare event is tiny - drought
    onset at a 0.87 % base rate gives about 0.05. A ridge of the same order then
    dominates and crushes every logit to zero. On real drought data, ridge=0.05
    returned 0.200/0.203/0.200/0.197/0.200: the untouched starting point,
    indistinguishable from a considered answer.
    """

    def _rare(self, n: int = 20_000) -> pd.DataFrame:
        rng = np.random.default_rng(9)
        a = rng.uniform(0, 1, n)
        b = rng.uniform(0, 1, n)
        # ~1 % base rate, driven entirely by `a`
        y = rng.uniform(0, 1, n) < 0.02 * a
        return pd.DataFrame({"a": a, "b": b, "y": y})

    def test_a_large_ridge_collapses_to_uniform_weights(self) -> None:
        fit = F.fit_composite(self._rare(), ["a", "b"], "y", ridge=0.05)
        assert fit.weights[0] == pytest.approx(0.5, abs=0.02), (
            "a large ridge should pin the weights at uniform - if this ever "
            "stops being true the trap has changed shape"
        )

    def test_a_small_ridge_lets_the_fit_find_the_signal(self) -> None:
        fit = F.fit_composite(self._rare(), ["a", "b"], "y", ridge=1e-4)
        assert fit.as_config()["a"] > 0.7

    def test_the_default_ridge_is_small_enough_to_explore(self) -> None:
        """Guards the default itself, which was wrong by about 100x."""
        assert F.DEFAULT_RIDGE <= 1e-3
        fit = F.fit_composite(self._rare(), ["a", "b"], "y")
        assert fit.as_config()["a"] > 0.6


@pytest.mark.unit
class TestBlockedFit:
    def test_a_single_feature_fit_matches_the_raw_feature_per_fold(self) -> None:
        """The pooling trap, pinned.

        For ONE feature a fitted composite is a monotone transform of it, so the
        AUC inside each fold must be identical to the raw feature's. Scoring
        pooled out-of-fold values instead breaks this - each fold brings its own
        intercept, so a high-intercept fold's rows outrank a low one's
        regardless of merit. That cost 0.07 AUC before it was noticed.
        """
        frame = _synthetic()
        result = F.blocked_fit(frame, ["a"], "y", "fold", ridge=1e-6)
        for fold, auc in result.per_fold_auc.items():
            held = frame[frame["fold"] == int(fold)]
            assert auc == pytest.approx(M.roc_auc(held["y"], held["a"]), abs=1e-9)

    def test_it_reports_the_fold_spread_not_just_a_mean(self) -> None:
        result = F.blocked_fit(_synthetic(), ["a", "b", "c"], "y", "fold")
        assert result.folds_measurable == 5
        assert np.isfinite(result.auc_std)

    def test_folds_with_no_positive_case_are_skipped(self) -> None:
        frame = _synthetic()
        frame.loc[frame["fold"] == 0, "y"] = False
        result = F.blocked_fit(frame, ["a", "b", "c"], "y", "fold")
        assert "0" not in result.per_fold_auc
        assert result.folds_measurable == 4

    def test_every_fold_contributes_its_own_weights(self) -> None:
        result = F.blocked_fit(_synthetic(), ["a", "b", "c"], "y", "fold")
        assert set(result.fold_weights) == set(result.per_fold_auc)


@pytest.mark.unit
class TestWeightStability:
    def test_it_reports_how_far_each_weight_moves(self) -> None:
        """The criterion for shipping a fitted weight.

        A weight that swings between folds is fitted to those folds rather than
        to the physics, and no mean AUC redeems that.
        """
        result = F.blocked_fit(_synthetic(), ["a", "b", "c"], "y", "fold",
                               ridge=1e-4)
        table = F.weight_stability(result)
        assert set(table.columns) == {"mean", "std", "min", "max", "spread"}
        assert table.loc["a", "mean"] > table.loc["b", "mean"]
        assert (table["spread"] >= 0).all()

    def test_an_unfitted_result_gives_an_empty_table(self) -> None:
        assert F.weight_stability(F.BlockedResult(0.0, 0.0, 0.0, 0)).empty
