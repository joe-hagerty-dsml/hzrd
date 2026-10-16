"""Tests for the composite weight refit harness.

The harness exists because four composites lose to one of their own inputs,
and its whole value is in *which* baseline it compares against. A refit scored
against the shipped hand-chosen weights will nearly always look like a win -
that is what fitting does - and that comparison says nothing about whether the
composite earns its complexity. So most of what follows pins the baseline, not
the fit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples"))

import fit_composite_weights as FIT  # noqa: E402


@pytest.mark.unit
class TestTermNormalisation:
    def test_a_term_is_mapped_onto_the_unit_interval(self) -> None:
        frame = pd.DataFrame({"a": [2.0, 4.0, 6.0]})
        out = FIT.normalise_terms(frame, ["a"])
        assert list(out["a"]) == pytest.approx([0.0, 0.5, 1.0])

    def test_a_constant_term_becomes_a_half_not_amplified_round_off(
        self,
    ) -> None:
        """Dividing by a zero span is the trap that turned the mock weather
        into rescaled mantissa noise; 0.5 says "no information" instead."""
        frame = pd.DataFrame({"a": [3.0, 3.0, 3.0]})
        out = FIT.normalise_terms(frame, ["a"])
        assert list(out["a"]) == pytest.approx([0.5, 0.5, 0.5])

    def test_an_all_nan_term_becomes_zero_rather_than_nan(self) -> None:
        """A NaN column would poison the whole design matrix."""
        frame = pd.DataFrame({"a": [np.nan, np.nan]})
        out = FIT.normalise_terms(frame, ["a"])
        assert list(out["a"]) == [0.0, 0.0]
        assert out["a"].notna().all()

    def test_a_nan_inside_a_real_term_fills_to_the_minimum(self) -> None:
        frame = pd.DataFrame({"a": [2.0, np.nan, 6.0]})
        out = FIT.normalise_terms(frame, ["a"])
        assert out["a"].notna().all()
        assert out["a"].iloc[1] == pytest.approx(0.0)

    def test_other_columns_are_untouched(self) -> None:
        frame = pd.DataFrame({"a": [1.0, 2.0], "label": [0, 1]})
        out = FIT.normalise_terms(frame, ["a"])
        assert list(out["label"]) == [0, 1]


def _frame(n: int = 400, *, seed: int = 0) -> pd.DataFrame:
    """Two folds, a rare label, and three predictors of known quality."""
    rng = np.random.default_rng(seed)
    label = (rng.uniform(size=n) < 0.05).astype(int)
    return pd.DataFrame({
        "state": np.where(np.arange(n) < n // 2, "RI", "MA"),
        "label": label,
        # Perfectly informative, moderately informative, and pure noise.
        "strong": label + rng.normal(0.0, 0.05, n),
        "weak": label + rng.normal(0.0, 1.5, n),
        "noise": rng.normal(0.0, 1.0, n),
        # Perfectly INVERTED: the same information with the sign flipped.
        "inverted": -(label + rng.normal(0.0, 0.05, n)),
        "index": label + rng.normal(0.0, 0.8, n),
        # Terms reach the sample key-prefixed, as `term_columns` builds them.
        "h__strong": label + rng.normal(0.0, 0.05, n),
        "h__weak": label + rng.normal(0.0, 1.5, n),
        "h__noise": rng.normal(0.0, 1.0, n),
        "h__inverted": -(label + rng.normal(0.0, 0.05, n)),
    })


@pytest.mark.unit
class TestPerFoldScoring:
    def test_a_strong_predictor_scores_near_one(self) -> None:
        frame = _frame()
        scores = FIT.per_fold_auc(frame, "strong", "label", "state")
        assert scores.size == 2
        assert scores.mean() > 0.95

    def test_noise_scores_near_a_half(self) -> None:
        frame = _frame()
        scores = FIT.per_fold_auc(frame, "noise", "label", "state")
        assert abs(scores.mean() - 0.5) < 0.2

    def test_a_fold_with_no_events_is_skipped_not_scored_as_half(self) -> None:
        """AUC is undefined on a single-class fold, and scoring it as 0.5
        would drag every mean toward chance by an arbitrary amount."""
        frame = _frame()
        frame.loc[frame["state"] == "MA", "label"] = 0
        scores = FIT.per_fold_auc(frame, "strong", "label", "state")
        assert scores.size == 1

    def test_an_all_event_fold_is_skipped_too(self) -> None:
        frame = _frame()
        frame.loc[frame["state"] == "MA", "label"] = 1
        assert FIT.per_fold_auc(frame, "strong", "label", "state").size == 1


def _composite(**overrides) -> FIT.Composite:
    kwargs = {
        "key": "h", "index_column": "index",
        "terms": ("weak", "noise"),
        "config_fields": ("w_weak", "w_noise"),
        "baselines": ("strong",),
        "event_types": ("X",),
    }
    kwargs.update(overrides)
    return FIT.Composite(**kwargs)


@pytest.mark.unit
class TestTheBaselineIsTheBestSingleInput:
    """The point of the harness. A composite must beat its best ingredient,
    not merely its own previous weights."""

    def test_a_declared_baseline_can_win(self) -> None:
        name, auc = FIT.best_single_input(
            _frame(), _composite(), "label", "state",
        )
        assert name == "strong"
        assert auc > 0.95

    def test_a_component_can_win_too(self) -> None:
        """Not just the declared baselines - an individual term counts, which
        is how 'the composite loses to one of its own inputs' gets caught."""
        name, auc = FIT.best_single_input(
            _frame(),
            _composite(terms=("strong", "noise"), baselines=("weak",)),
            "label", "state",
        )
        # Terms are key-prefixed in the sample, baselines are not.
        assert name == "h__strong"
        assert auc > 0.95

    def test_the_shipped_index_is_a_candidate(self) -> None:
        frame = _frame()
        frame["strong"] = frame["noise"]  # remove the strong baseline
        name, _ = FIT.best_single_input(
            frame, _composite(terms=("noise",), config_fields=("w_noise",)),
            "label", "state",
        )
        assert name == "index"

    def test_an_inverted_predictor_is_scored_on_its_magnitude(self) -> None:
        """A predictor anti-correlated with the label carries the same
        information with a sign flip. Scoring it raw reads as "no signal",
        which is exactly how thermal's cold defect hid: AUC 0.118 is strong
        skill pointing the wrong way, not an absence of skill."""
        frame = _frame()
        frame["strong"] = frame["noise"]
        name, auc = FIT.best_single_input(
            frame,
            _composite(terms=("inverted",), config_fields=("w_inverted",),
                       baselines=()),
            "label", "state",
        )
        assert "inverted" in name
        assert auc > 0.95

    def test_a_missing_column_is_skipped_not_fatal(self) -> None:
        """A sample built before a term existed must still score the rest."""
        name, auc = FIT.best_single_input(
            _frame(),
            _composite(terms=("weak", "absent_column"),
                       config_fields=("w_weak", "w_absent")),
            "label", "state",
        )
        assert name == "strong"
        assert np.isfinite(auc)


@pytest.mark.unit
class TestTheCompositeDeclarationsAreConsistent:
    """A mismatch here assigns the runoff weight to the burst term and still
    prints a plausible config."""

    def test_every_composite_names_one_field_per_term(self) -> None:
        for composite in FIT.COMPOSITES:
            assert len(composite.terms) == len(composite.config_fields), (
                composite.key
            )

    def test_the_config_fields_exist_on_the_shipped_config(self) -> None:
        """The printed weights are meant to paste straight into the config, so
        a renamed field must fail here rather than in a copy-paste."""
        import importlib

        for composite in FIT.COMPOSITES:
            module = importlib.import_module(
                f"hazard_platform.hazards.{composite.key}.config",
            )
            # Pick the hazard's OWN top-level config. Matching on
            # "ModelConfig" alone picks SmoothingModelConfig alphabetically,
            # which has no hazard_index and fails for the wrong reason.
            names = [
                name for name in dir(module)
                if name.endswith("HazardModelConfig")
            ]
            assert len(names) == 1, f"{composite.key}: {names}"
            index = getattr(module, names[0])().hazard_index
            missing = [
                field for field in composite.config_fields
                if not hasattr(index, field)
            ]
            assert not missing, f"{composite.key}: {missing}"

    def test_the_terms_match_the_declarations_in_the_validator(self) -> None:
        from validate_hazards_storm_events import (
            FLOOD_TERMS,
            SNOW_TERMS,
            SOIL_TERMS,
            WIND_TERMS,
        )

        declared = {"wind": WIND_TERMS, "snow": SNOW_TERMS,
                    "soil": SOIL_TERMS, "flood": FLOOD_TERMS}
        for composite in FIT.COMPOSITES:
            assert composite.terms == declared[composite.key]

    def test_every_term_is_a_real_gold_column(self) -> None:
        """A term that is not in gold never reaches the sample, and the
        harness would report 'sample lacks ...' forever."""
        import importlib

        for composite in FIT.COMPOSITES:
            module = importlib.import_module(
                f"hazard_platform.hazards.{composite.key}.schemas",
            )
            schema = next(
                getattr(module, name) for name in dir(module)
                if name.startswith("HAZARD_DAILY_")
            )
            available = {field.name for field in schema.fields}
            missing = [t for t in composite.terms if t not in available]
            assert not missing, f"{composite.key}: {missing}"


@pytest.mark.unit
class TestAConstantPredictorIsNotScored:
    """A predictor that does not vary cannot correlate with anything, and the
    honest output is NaN with a reason rather than a small number.

    This exists because of a real failure. ``surge_exposure`` was measured on
    a run whose elevation and coast distance had fallen back to constants, so
    it was EXACTLY constant across every county - and it scored +0.0159, a
    tie-handling artefact indistinguishable from a weak positive signal. It
    was reported with a caveat and moved past. Re-measured with the input
    actually varying, the same term scores +0.3255 and is the strongest in
    the model. A caveat was not enough; the check has to be mechanical.
    """

    @staticmethod
    def _guard():
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))
        from validate_tropical_cyclone import spread_or_nan

        return spread_or_nan

    def test_a_constant_predictor_scores_nan(self) -> None:
        guard = self._guard()
        assert np.isnan(guard(np.full(500, 0.25), "constant"))

    def test_an_all_zero_predictor_scores_nan(self) -> None:
        """The exact shape the surge term took: zero everywhere."""
        guard = self._guard()
        assert np.isnan(guard(np.zeros(500), "all zero"))

    def test_a_varying_predictor_is_scored(self) -> None:
        guard = self._guard()
        assert np.isfinite(guard(np.linspace(0.0, 1.0, 500), "varying"))

    def test_a_tiny_but_real_spread_is_still_scored(self) -> None:
        """The guard must catch constants, not merely small ranges - a term
        can be weak and still informative."""
        guard = self._guard()
        values = np.linspace(0.40, 0.41, 500)
        assert np.isfinite(guard(values, "narrow"))

    def test_an_all_nan_predictor_scores_nan(self) -> None:
        guard = self._guard()
        assert np.isnan(guard(np.full(50, np.nan), "all nan"))
