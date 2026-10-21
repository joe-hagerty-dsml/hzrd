"""A declared baseline must reach the scored sample, or the run must fail.

This exists because of a result that stood for three weeks. The thermal
targets declared ``temperature_max_c`` and ``neg_temperature_min_c`` as
their baselines, the hand-kept column list in ``run_county`` did not carry
either, and ``score_target`` skipped a missing baseline in silence. So
thermal - the ONLY composite in that harness to beat its baseline - was
never compared to one. Its 0.885 and 0.846 sat in a committed table with
nothing beside them, which reads exactly like having cleared a bar.

A missing baseline is worse than a weak result: it REMOVES the test while
leaving the number looking tested.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

import validate_hazards_storm_events as V


@pytest.mark.unit
class TestEveryDeclaredBaselineIsCarried:
    """The carried list is DERIVED from the declarations, not kept beside."""

    def test_the_carried_list_covers_every_declared_baseline(self) -> None:
        declared = {b for t in V.TARGETS for b in t.baselines}
        assert declared == set(V.declared_baselines())

    def test_the_two_thermal_baselines_are_included(self) -> None:
        """The specific columns that were missing."""
        carried = set(V.declared_baselines())
        assert "temperature_max_c" in carried
        assert "neg_temperature_min_c" in carried

    def test_every_carried_column_is_actually_produced(self) -> None:
        """Deriving the list is only half the fix.

        A baseline can be declared, carried into the list, and still never
        appear - because nothing computes it. So each one is checked
        against a frame carrying the raw gridMET columns the readers
        actually emit.
        """
        met = pd.DataFrame({
            "date": pd.date_range("2015-01-01", periods=5),
            "wind_speed_mps": np.linspace(2, 12, 5),
            "precipitation_mm": np.linspace(0, 20, 5),
            "temperature_mean_c": np.linspace(-5, 25, 5),
            "temperature_max_c": np.linspace(0, 32, 5),
            "temperature_min_c": np.linspace(-12, 18, 5),
            "liquid_precipitation_mm": np.linspace(0, 15, 5),
        })
        derived = V._add_derived(met)
        missing = [
            name for name in V.declared_baselines()
            if name not in derived.columns
        ]
        assert not missing, f"declared but never computed: {missing}"


@pytest.mark.unit
class TestAMissingBaselineRaises:
    """The silent skip, converted into a stop."""

    @staticmethod
    def _sample(*, with_baseline: bool) -> pd.DataFrame:
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({
            "event__thermal_heat": rng.integers(0, 2, 200),
            "thermal__thermal_hazard_index": rng.uniform(0, 1, 200),
            "year": np.repeat([2015, 2016], 100),
            "state": np.repeat(["OK", "KS"], 100),
        })
        if with_baseline:
            frame["temperature_max_c"] = rng.uniform(-5, 40, 200)
            frame["temperature_extremity"] = rng.uniform(0, 25, 200)
        return frame

    @property
    def _heat_target(self) -> V.Target:
        return next(t for t in V.TARGETS if t.tag == "thermal_heat")

    def test_scoring_without_the_declared_baseline_raises(self) -> None:
        with pytest.raises(RuntimeError, match="declares the baseline"):
            V.score_target(self._sample(with_baseline=False), self._heat_target)

    def test_the_message_forbids_the_obvious_wrong_fix(self) -> None:
        """Dropping the baseline to make the error go away is the wrong
        move, so the message says so."""
        with pytest.raises(RuntimeError) as caught:
            V.score_target(self._sample(with_baseline=False), self._heat_target)
        assert "do not drop the baseline" in str(caught.value)

    def test_scoring_WITH_the_baseline_produces_a_bar(self) -> None:
        table = V.score_target(self._sample(with_baseline=True),
                               self._heat_target)
        assert table["is_baseline"].sum() == 2, (
            "both declared baselines must appear as rows"
        )
        assert (~table["is_baseline"]).sum() >= 1


@pytest.mark.unit
class TestAMissingPREDICTORStillWarns:
    """A predictor is a different case and must not raise.

    A composite that failed to produce a column is a run that went wrong
    upstream, and the harness already logs and continues so one broken
    hazard does not take the other five down. Only the BASELINE - the bar
    itself - is fatal.
    """

    def test_a_missing_predictor_is_skipped_not_fatal(self, caplog) -> None:
        rng = np.random.default_rng(5)
        frame = pd.DataFrame({
            "event__thermal_heat": rng.integers(0, 2, 120),
            "temperature_max_c": rng.uniform(-5, 40, 120),
            "temperature_extremity": rng.uniform(0, 25, 120),
            "year": np.repeat([2015, 2016], 60),
            "state": np.repeat(["OK", "KS"], 60),
        })
        target = next(t for t in V.TARGETS if t.tag == "thermal_heat")
        table = V.score_target(frame, target)
        assert table["is_baseline"].all(), "only baselines should have scored"
        assert len(table) == 2


@pytest.mark.unit
class TestAGoldSourcedBarIsFetchedFromGold:
    """The second instance of the same defect, found by the guard itself.

    ``liquid_precipitation_mm`` is flood's rain/snow partition - a column
    the FLOOD PIPELINE produces, absent from gridMET. Declared as a met
    baseline it could never have resolved, and the hand-kept carry list
    filtered it against ``met.columns`` in silence. So flood appeared to
    face two bars and faced one, for three weeks, while losing to that one.
    """

    def test_flood_declares_it_on_the_gold_side(self) -> None:
        flood = next(t for t in V.TARGETS if t.key == "flood")
        assert "liquid_precipitation_mm" in flood.gold_baselines
        assert "liquid_precipitation_mm" not in flood.baselines

    def test_it_is_not_requested_from_the_met_frame(self) -> None:
        """Requesting it from met is what silently failed before."""
        assert "liquid_precipitation_mm" not in V.declared_baselines()

    def test_the_flood_pipeline_really_emits_it(self) -> None:
        """A gold bar is only a bar if the pipeline produces the column."""
        from hazard_platform.hazards.flood.schemas import HAZARD_DAILY_FLOOD

        # ``register`` returns the StructType itself, so the fields are on
        # ``.fields``. The first version of this read ``.schema.fields``,
        # found nothing, and concluded the column was not emitted - a test
        # reading the wrong attribute and reporting a defect that did not
        # exist, which is the same silent-skip shape this file is about.
        emitted = {field.name for field in HAZARD_DAILY_FLOOD.fields}
        assert "liquid_precipitation_mm" in emitted
        flood = next(t for t in V.TARGETS if t.key == "flood")
        assert set(flood.gold_baselines) <= emitted

    def test_a_gold_bar_is_scored_with_the_hazard_prefix(self) -> None:
        rng = np.random.default_rng(11)
        frame = pd.DataFrame({
            "event__flood": rng.integers(0, 2, 200),
            "flood__flood_hazard_index": rng.uniform(0, 1, 200),
            "flood__liquid_precipitation_mm": rng.uniform(0, 40, 200),
            "precipitation": rng.uniform(0, 40, 200),
            "year": np.repeat([2015, 2016], 100),
            "state": np.repeat(["OK", "KS"], 100),
        })
        target = next(t for t in V.TARGETS if t.key == "flood")
        table = V.score_target(frame, target)
        bars = set(table.loc[table["is_baseline"], "predictor"])
        assert bars == {"precipitation", "flood__liquid_precipitation_mm"}

    def test_a_missing_gold_bar_names_the_GOLD_frame(self) -> None:
        """Not the met frame, which is where the first message pointed."""
        rng = np.random.default_rng(13)
        frame = pd.DataFrame({
            "event__flood": rng.integers(0, 2, 120),
            "flood__flood_hazard_index": rng.uniform(0, 1, 120),
            "precipitation": rng.uniform(0, 40, 120),
            "year": np.repeat([2015, 2016], 60),
            "state": np.repeat(["OK", "KS"], 60),
        })
        target = next(t for t in V.TARGETS if t.key == "flood")
        with pytest.raises(RuntimeError, match="gold frame"):
            V.score_target(frame, target)


@pytest.mark.unit
class TestNoDeclaredBarCanBeUnreachable:
    """A sweep over every target, so a third instance cannot hide.

    Two of the six targets declared a bar that the harness could not
    resolve. Both were found one at a time - thermal by reading the
    results table, flood by the guard firing. This asserts the property
    directly for all of them.
    """

    def test_every_met_bar_is_produced_by_add_derived(self) -> None:
        met = pd.DataFrame({
            "date": pd.date_range("2015-01-01", periods=5),
            "wind_speed_mps": np.linspace(2, 12, 5),
            "precipitation_mm": np.linspace(0, 20, 5),
            "temperature_mean_c": np.linspace(-5, 25, 5),
            "temperature_max_c": np.linspace(0, 32, 5),
            "temperature_min_c": np.linspace(-12, 18, 5),
        })
        available = set(V._add_derived(met).columns)
        for target in V.TARGETS:
            unreachable = set(target.baselines) - available
            assert not unreachable, (
                f"{target.tag} declares met bar(s) {unreachable} that "
                "_add_derived does not produce"
            )

    def test_every_gold_bar_is_emitted_by_its_hazard(self) -> None:
        import importlib

        from pyspark.sql.types import StructType

        checked = 0
        for target in V.TARGETS:
            if not target.gold_baselines:
                continue
            module = importlib.import_module(
                f"hazard_platform.hazards.{target.key}.schemas",
            )
            emitted: set[str] = set()
            for value in vars(module).values():
                if isinstance(value, StructType):
                    emitted |= {field.name for field in value.fields}
            assert emitted, f"no StructType found in {target.key}.schemas"
            unreachable = set(target.gold_baselines) - emitted
            assert not unreachable, (
                f"{target.tag} declares gold bar(s) {unreachable} that "
                f"{target.key} does not emit"
            )
            checked += 1
        # An empty sweep would pass vacuously, which is how a guard comes
        # to be trusted without ever having run.
        assert checked > 0, "no target declares a gold baseline"
