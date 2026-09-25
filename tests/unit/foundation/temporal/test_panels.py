"""Unit tests for foundation/temporal/panels.py.

The panel helper is pure batching: what it must guarantee is that the
cells it groups keep their own rows, that ragged coverage lands in
separate panels, and that ``max_cells_per_panel`` changes nothing but the
number of panels. Hazard-level result-neutrality is pinned separately in
each pipeline's tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.foundation.temporal import panels


def _frame(
    cells: tuple[str, ...] = ("cB", "cA", "cC"),
    n_days: int = 6,
    *,
    ragged: bool = False,
) -> pd.DataFrame:
    """Rows in deliberately non-alphabetical cell order.

    First-appearance order is cB, cA, cC, which is what a caller looping
    over ``df[cell_col].unique()`` would have seen.
    """
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for i, cell in enumerate(cells):
        span = dates[: n_days - 2 * (i % 2)] if ragged else dates
        for j, day in enumerate(span):
            rows.append({"h3_index_res9": cell, "date": day, "v": 100 * i + j})
    return pd.DataFrame(rows)


@pytest.mark.unit
class TestSortForPanels:
    def test_orders_by_first_appearance_then_date(self) -> None:
        df = _frame().sample(frac=1.0, random_state=0)  # shuffle rows
        out = panels.sort_for_panels(df)
        # cB appeared first in the *shuffled* frame's own order.
        first_seen = list(dict.fromkeys(df["h3_index_res9"]))
        assert list(dict.fromkeys(out["h3_index_res9"])) == first_seen
        for _, group in out.groupby("h3_index_res9", sort=False):
            assert group["date"].is_monotonic_increasing

    def test_coerces_dates_and_resets_index(self) -> None:
        df = _frame()
        df["date"] = df["date"].astype(str)
        out = panels.sort_for_panels(df)
        assert pd.api.types.is_datetime64_any_dtype(out["date"])
        assert out.index.tolist() == list(range(len(out)))

    def test_does_not_mutate_the_caller_frame(self) -> None:
        df = _frame()
        before = df.copy()
        panels.sort_for_panels(df)
        pd.testing.assert_frame_equal(df, before)


@pytest.mark.unit
class TestBuildCellPanels:
    def test_single_date_axis_gives_one_panel(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        built = panels.build_cell_panels(sorted_df)
        assert len(built) == 1
        assert built[0].n_cells == 3
        assert built[0].n_days == 6
        assert list(built[0].cells) == ["cB", "cA", "cC"]

    def test_gather_returns_each_cells_own_rows(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        got = panel.gather(sorted_df["v"].to_numpy())
        assert got.shape == (3, 6)
        # Row i must hold exactly cell i's values, in date order.
        for i, cell in enumerate(panel.cells):
            expected = sorted_df.loc[
                sorted_df["h3_index_res9"] == cell, "v"
            ].to_numpy()
            np.testing.assert_array_equal(got[i], expected)

    def test_ragged_coverage_splits_panels_by_date_axis(self) -> None:
        sorted_df = panels.sort_for_panels(_frame(ragged=True))
        built = panels.build_cell_panels(sorted_df)
        assert len(built) == 2
        assert sorted(p.n_days for p in built) == [4, 6]
        # Every cell appears exactly once across all panels.
        seen = [c for p in built for c in p.cells]
        assert sorted(seen) == ["cA", "cB", "cC"]

    @pytest.mark.parametrize("max_cells", [1, 2, 3, 99])
    def test_max_cells_changes_only_the_panel_count(self, max_cells: int) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        built = panels.build_cell_panels(sorted_df, max_cells_per_panel=max_cells)
        assert len(built) == -(-3 // max_cells)  # ceil(3 / max_cells)
        # The union of gathered values is identical regardless of batching.
        values = sorted_df["v"].to_numpy()
        gathered = sorted(
            row.tolist() for p in built for row in p.gather(values)
        )
        reference = sorted(
            row.tolist()
            for p in panels.build_cell_panels(sorted_df)
            for row in p.gather(values)
        )
        assert gathered == reference

    def test_zero_max_cells_is_floored_to_one(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        built = panels.build_cell_panels(sorted_df, max_cells_per_panel=0)
        assert len(built) == 3
        assert all(p.n_cells == 1 for p in built)

    def test_keep_cells_drops_the_rest(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        built = panels.build_cell_panels(sorted_df, keep_cells={"cA", "cC"})
        assert sorted(c for p in built for c in p.cells) == ["cA", "cC"]

    def test_dropping_a_cell_does_not_shift_the_others(self) -> None:
        """The dropped cell's rows must not leak into its neighbours."""
        sorted_df = panels.sort_for_panels(_frame())
        values = sorted_df["v"].to_numpy()
        kept = panels.build_cell_panels(sorted_df, keep_cells={"cA", "cC"})[0]
        full = panels.build_cell_panels(sorted_df)[0]
        full_by_cell = dict(zip(full.cells, full.gather(values), strict=True))
        for cell, row in zip(kept.cells, kept.gather(values), strict=True):
            np.testing.assert_array_equal(row, full_by_cell[cell])

    def test_empty_frame_gives_no_panels(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        assert panels.build_cell_panels(sorted_df.iloc[:0]) == []

    def test_unsorted_frame_raises(self) -> None:
        with pytest.raises(ValueError, match="panel-sorted"):
            panels.build_cell_panels(_frame())

    def test_cell_rank_tracks_first_appearance(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        assert panel.cell_rank.tolist() == [0, 1, 2]


@pytest.mark.unit
class TestFlatten:
    def test_round_trips_a_gathered_panel(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        got = panel.gather(sorted_df["v"].to_numpy())
        np.testing.assert_array_equal(panel.flatten(got), got.reshape(-1))

    def test_broadcasts_a_per_cell_vector(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        out = panel.flatten(np.array([1.0, 2.0, 3.0]))
        assert out.tolist() == [1.0] * 6 + [2.0] * 6 + [3.0] * 6

    def test_broadcasts_a_scalar(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        assert panel.flatten(np.float64(4.0)).tolist() == [4.0] * 18


@pytest.mark.unit
class TestRestorePanelOrder:
    def test_reorders_ragged_panels_to_cell_then_date(self) -> None:
        """Concatenated ragged panels come back in canonical order."""
        sorted_df = panels.sort_for_panels(_frame(ragged=True))
        built = panels.build_cell_panels(sorted_df)
        frames = [
            pd.DataFrame({
                "h3_index_res9": np.repeat(p.cells, p.n_days),
                "timestamp": np.tile(p.dates.to_numpy(), p.n_cells),
                "v": p.flatten(p.gather(sorted_df["v"].to_numpy())),
                "_panel_cell_rank": np.repeat(p.cell_rank, p.n_days),
            })
            for p in built
        ]
        restored = panels.restore_panel_order(
            pd.concat(frames, ignore_index=True),
        )
        assert "_panel_cell_rank" not in restored.columns
        # Same order a per-cell loop over the sorted frame would produce.
        pd.testing.assert_frame_equal(
            restored[["h3_index_res9", "v"]],
            sorted_df[["h3_index_res9", "v"]].reset_index(drop=True),
        )

    def test_broadcasts_a_per_cell_column_vector(self) -> None:
        """``(n_cells, 1)`` is per-cell, not a short panel.

        Pipelines build per-cell values in this shape so they broadcast
        against panels in arithmetic. Reshaping one instead of broadcasting
        it silently emits ``n_cells`` values where ``n_cells * n_days``
        were expected, which surfaces far downstream as a DataFrame
        length mismatch.
        """
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        out = panel.flatten(np.array([[1.0], [2.0], [3.0]]))
        assert out.shape == (panel.n_cells * panel.n_days,)
        assert out.tolist() == [1.0] * 6 + [2.0] * 6 + [3.0] * 6

    def test_column_vector_and_1d_agree(self) -> None:
        sorted_df = panels.sort_for_panels(_frame())
        panel = panels.build_cell_panels(sorted_df)[0]
        values = np.array([4.0, 5.0, 6.0])
        np.testing.assert_array_equal(
            panel.flatten(values), panel.flatten(values[:, None]),
        )
