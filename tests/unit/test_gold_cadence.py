"""Sub-daily wind gold must not be silently reduced by its consumers.

Three hazards read ``gold.grid_daily_wind`` and join it on
``(h3_index_res9, date)`` after ``drop_duplicates``. That was safe while
the wind hazard could only emit one row per cell-day. It can now be run at
hourly cadence, and then ``drop_duplicates`` keeps whichever row sorts
first - midnight's wind standing in for the whole day, with no warning.

These tests pin the refusal, and the first of them demonstrates the
failure it prevents rather than describing it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.hazards.gold_cadence import assert_daily_gold


@pytest.mark.unit
class TestTheSilentReductionItPrevents:
    def test_drop_duplicates_keeps_MIDNIGHT_not_the_peak(self) -> None:
        """The actual mechanism, shown on a day with a clear peak.

        Hour 00 is calm and hour 14 is a gale. The join's own reduction
        keeps the calm one, so a downstream hazard reading this frame sees
        a quiet day. No error, no NaN, no clue.
        """
        hours = pd.date_range("2020-06-01", periods=24, freq="1h")
        gold = pd.DataFrame({
            "h3_index_res9": "cell_A",
            "date": hours.normalize().strftime("%Y-%m-%d"),
            "timestamp": hours,
            "wind_speed_gust_mps": np.where(hours.hour == 14, 38.0, 3.0),
        })
        kept = gold.drop_duplicates(subset=["h3_index_res9", "date"])
        assert len(kept) == 1
        assert kept["wind_speed_gust_mps"].iloc[0] == 3.0
        assert gold["wind_speed_gust_mps"].max() == 38.0

    def test_the_guard_refuses_that_frame(self) -> None:
        hours = pd.date_range("2020-06-01", periods=24, freq="1h")
        gold = pd.DataFrame({
            "h3_index_res9": "cell_A",
            "date": hours.normalize().strftime("%Y-%m-%d"),
        })
        with pytest.raises(ValueError, match="SUB-DAILY"):
            assert_daily_gold(gold, source="wind hazard gold")


@pytest.mark.unit
class TestWhatItAccepts:
    def test_one_row_per_cell_day_passes(self) -> None:
        days = pd.date_range("2020-06-01", periods=10, freq="D")
        gold = pd.DataFrame({
            "h3_index_res9": np.repeat(["a", "b"], len(days)),
            "date": np.tile(days.strftime("%Y-%m-%d"), 2),
        })
        assert_daily_gold(gold, source="wind hazard gold")

    def test_an_empty_or_missing_frame_passes(self) -> None:
        """The consumers already handle those by falling back to met wind."""
        assert_daily_gold(None, source="wind hazard gold")
        assert_daily_gold(pd.DataFrame(), source="wind hazard gold")

    def test_a_frame_without_the_join_keys_passes(self) -> None:
        """Not this function's contract to enforce; the join will complain."""
        assert_daily_gold(
            pd.DataFrame({"something_else": [1, 2]}),
            source="wind hazard gold",
        )

    def test_the_same_day_in_two_CELLS_is_not_sub_daily(self) -> None:
        """The count must be per cell-day, not per day."""
        gold = pd.DataFrame({
            "h3_index_res9": ["a", "b", "c"],
            "date": ["2020-06-01"] * 3,
        })
        assert_daily_gold(gold, source="wind hazard gold")


@pytest.mark.unit
class TestTheMessage:
    def _hourly(self) -> pd.DataFrame:
        hours = pd.date_range("2020-06-01", periods=24, freq="1h")
        return pd.DataFrame({
            "h3_index_res9": "cell_A",
            "date": hours.normalize().strftime("%Y-%m-%d"),
        })

    def test_it_names_the_cell_and_the_day(self) -> None:
        with pytest.raises(ValueError) as caught:
            assert_daily_gold(self._hourly(), source="wind hazard gold")
        message = str(caught.value)
        assert "cell_A" in message
        assert "2020-06-01" in message
        assert "24 rows" in message

    def test_it_names_the_choice_the_caller_has_to_make(self) -> None:
        """Because 'max' and 'mean' are different models, not a detail."""
        with pytest.raises(ValueError) as caught:
            assert_daily_gold(self._hourly(), source="wind hazard gold")
        message = str(caught.value)
        assert "'max'" in message
        assert "'mean'" in message


@pytest.mark.unit
class TestEveryWindGoldConsumerIsGuarded:
    """A checklist test: the guard is only worth having everywhere.

    Named explicitly rather than discovered, so adding a fourth consumer
    without the guard fails here instead of silently reading midnight.
    """

    #: Galloping was NOT in this list when it was first written, and this
    #: test is how that was found: it reads wind gold through a generic
    #: ``_align_gold(met, gold_df, columns, label)`` shared with its other
    #: upstream inputs, so a grep for the ``_align_wind`` the other three
    #: use missed it entirely.
    CONSUMERS = ("wind_fatigue", "salt_spray", "thermal_sag", "galloping")

    @pytest.mark.parametrize("hazard", CONSUMERS)
    def test_the_pipeline_calls_the_guard(self, hazard: str) -> None:
        import importlib
        import inspect

        module = importlib.import_module(
            f"hazard_platform.hazards.{hazard}.pipeline",
        )
        source = inspect.getsource(module)
        assert "assert_daily_gold(" in source, (
            f"{hazard} reads wind gold but does not assert its cadence"
        )

    def test_the_list_matches_what_actually_reads_wind_gold(self) -> None:
        """Catches a consumer added without being added here."""
        import pathlib

        root = pathlib.Path(
            "src/hazard_platform/hazards",
        )
        if not root.exists():      # installed rather than in-tree
            pytest.skip("source tree not available")
        readers = {
            path.parent.name
            for path in root.glob("*/pipeline.py")
            if "wind_gold_df" in path.read_text()
        }
        assert readers == set(self.CONSUMERS), (
            f"wind gold readers are {sorted(readers)}, guarded list is "
            f"{sorted(self.CONSUMERS)}"
        )
