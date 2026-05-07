"""Unit tests for foundation/temporal/state_init.py."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.temporal import state_init


@pytest.fixture
def history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell": ["a", "a", "a", "b", "b"],
            "variable": ["t", "t", "t", "t", "t"],
            "date": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-01", "2026-01-03"]
            ),
            "value": [10.0, 11.0, 12.0, 20.0, 21.0],
        }
    )


@pytest.fixture
def climatology() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell": ["a", "a", "b", "b", "c", "c"],
            "variable": ["t", "t", "t", "t", "t", "t"],
            "month": [1, 4, 1, 4, 1, 4],
            "value": [9.0, 15.0, 19.0, 25.0, 7.0, 13.0],
        }
    )


@pytest.mark.unit
class TestInitializeFromLatest:
    def test_picks_latest_per_group(self, history: pd.DataFrame) -> None:
        out = state_init.initialize_from_latest(
            history, time_col="date", value_col="value",
            group_cols=["cell", "variable"],
        )
        assert len(out) == 2
        a_row = out[out["cell"] == "a"].iloc[0]
        assert a_row["value"] == 12.0
        b_row = out[out["cell"] == "b"].iloc[0]
        assert b_row["value"] == 21.0

    def test_respects_as_of(self, history: pd.DataFrame) -> None:
        out = state_init.initialize_from_latest(
            history, time_col="date", value_col="value",
            group_cols=["cell", "variable"],
            as_of=pd.Timestamp("2026-01-02"),
        )
        a_row = out[out["cell"] == "a"].iloc[0]
        assert a_row["value"] == 11.0

    def test_empty_history_returns_empty(self) -> None:
        empty = pd.DataFrame(columns=["cell", "variable", "date", "value"])
        out = state_init.initialize_from_latest(
            empty, time_col="date", value_col="value",
            group_cols=["cell", "variable"],
        )
        assert out.empty


@pytest.mark.unit
class TestInitializeFromClimatology:
    def test_picks_target_bin(self, climatology: pd.DataFrame) -> None:
        out = state_init.initialize_from_climatology(
            climatology, group_cols=["cell", "variable"],
            bin_col="month", value_col="value", target_bin=1,
        )
        a_row = out[out["cell"] == "a"].iloc[0]
        assert a_row["value"] == 9.0
        c_row = out[out["cell"] == "c"].iloc[0]
        assert c_row["value"] == 7.0


@pytest.mark.unit
class TestInitializeWithFallback:
    def test_history_first_climatology_for_missing(
        self, history: pd.DataFrame, climatology: pd.DataFrame,
    ) -> None:
        out = state_init.initialize_with_fallback(
            history, climatology,
            time_col="date", value_col="value",
            group_cols=["cell", "variable"],
            bin_col="month", target_bin=1,
        )
        # a, b come from history; c only exists in climatology.
        cells = set(out["cell"].tolist())
        assert cells == {"a", "b", "c"}
        c_row = out[out["cell"] == "c"].iloc[0]
        assert c_row["init_source"] == "climatology"
        a_row = out[out["cell"] == "a"].iloc[0]
        assert a_row["init_source"] == "history"
