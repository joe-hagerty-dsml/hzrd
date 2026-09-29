"""Cell-panel batching for per-cell daily pipelines.

A hazard pipeline that loops ``for cell in cells`` pays Python and pandas
overhead once per cell, and typically re-scans the whole meteorology
frame to slice each one - which is quadratic in the cell count. The
kernels underneath are already vectorized over the time axis, so the loop
buys nothing.

This module turns that loop into **panels**: arrays of shape
``(n_cells, n_days)`` with time on the last axis, matching the convention
in :mod:`foundation.temporal.rolling` and the ``*_panel`` kernels in
:mod:`foundation.climatology.kernels`. A pipeline gathers each met column
into a panel with one fancy-index and calls the same kernels it already
called, once per panel instead of once per cell.

Panels are result-neutral. A panel groups cells that share an identical
date axis; cells with ragged coverage simply fall into smaller panels,
and ``max_cells_per_panel`` splits large groups further. Neither changes
any value - only the batching.

Typical use::

    met = sort_for_panels(met_df, cell_col="h3_index_res9", date_col="date")
    for panel in build_cell_panels(met, cell_col="h3_index_res9",
                                   date_col="date", keep_cells=support_index):
        t_min = panel.gather(met["temperature_min_c"].to_numpy())
        # t_min is (n_cells, n_days); kernels broadcast over it directly.

Sequential-in-time recursions still have to step day by day, but each
step becomes one vectorized call across every cell in the panel rather
than a scalar call per cell.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["CellPanel", "build_cell_panels", "sort_for_panels"]

_CELL_RANK_COLUMN = "_panel_cell_rank"


class CellPanel:
    """A set of cells sharing one date axis, plus their row positions.

    ``row_index`` has shape ``(n_cells, n_days)`` and indexes into the
    panel-sorted frame, so any column of that frame becomes a panel via
    :meth:`gather`.
    """

    __slots__ = ("cell_rank", "cells", "dates", "row_index")

    def __init__(
        self,
        cells: np.ndarray,
        row_index: np.ndarray,
        dates: pd.DatetimeIndex,
        cell_rank: np.ndarray,
    ) -> None:
        self.cells = cells
        self.row_index = row_index
        self.dates = dates
        # First-appearance rank of each cell in the original frame. Only
        # needed when ragged coverage splits a run across several panels:
        # emitting it lets the caller lexsort the concatenated result back
        # into canonical (cell, date) order. See restore_panel_order.
        self.cell_rank = cell_rank

    @property
    def n_cells(self) -> int:
        """Number of cells in this panel."""
        return int(self.row_index.shape[0])

    @property
    def n_days(self) -> int:
        """Length of the shared date axis."""
        return int(self.row_index.shape[1])

    def gather(self, values: np.ndarray) -> np.ndarray:
        """Lift a flat column of the sorted frame into an ``(n_cells, n_days)`` panel."""
        return np.asarray(values)[self.row_index]

    def flatten(self, panel: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`gather`: ravel a panel back to cell-major row order.

        Scalars, per-cell 1-D arrays and per-cell ``(n_cells, 1)`` column
        vectors are all broadcast to the panel shape first, so a quantity
        that is constant per cell can be emitted the same way as a full
        panel.

        The column-vector case matters in practice: pipelines routinely
        build per-cell values as ``(n_cells, 1)`` so they broadcast against
        panels in arithmetic, and handing one of those straight to a
        reshape would silently emit ``n_cells`` values where ``n_cells *
        n_days`` were expected.
        """
        arr = np.asarray(panel)
        target = (self.n_cells, self.n_days)
        if arr.ndim == 0:
            arr = np.broadcast_to(arr, target)
        elif arr.ndim == 1 and arr.shape[0] == self.n_cells:
            arr = np.broadcast_to(arr[:, None], target)
        elif arr.shape == (self.n_cells, 1):
            arr = np.broadcast_to(arr, target)
        return np.asarray(arr).reshape(-1)

    def __repr__(self) -> str:
        """Shape summary, for logs and test failure output."""
        return f"CellPanel(n_cells={self.n_cells}, n_days={self.n_days})"


def sort_for_panels(
    df: pd.DataFrame,
    *,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
) -> pd.DataFrame:
    """Sort a frame into (cell-first-appearance, date) order for panelling.

    Ranking cells by first appearance rather than by raw id means the
    natural panel layout already matches the row order a caller that
    looped over ``df[cell_col].unique()`` would have produced, so
    single-panel results need no reordering afterwards.

    Returns a new frame with a reset index and an internal rank column;
    pass it to :func:`build_cell_panels` unchanged.
    """
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    codes, _ = pd.factorize(out[cell_col], sort=False)
    out[_CELL_RANK_COLUMN] = codes
    out = out.sort_values([_CELL_RANK_COLUMN, date_col], kind="stable")
    return out.reset_index(drop=True)


def build_cell_panels(
    sorted_df: pd.DataFrame,
    *,
    cell_col: str = "h3_index_res9",
    date_col: str = "date",
    max_cells_per_panel: int = 1024,
    keep_cells: object = None,
) -> list[CellPanel]:
    """Partition the cells of a panel-sorted frame into panels.

    Args:
        sorted_df: Output of :func:`sort_for_panels`.
        cell_col: Cell identifier column.
        date_col: Date column, already datetime64 after sorting.
        max_cells_per_panel: Cap on panel width. Bounds the panel working
            set; does not change results. Floored at 1.
        keep_cells: Optional container supporting ``in`` (a dict, set or
            index). Cells outside it are dropped and logged once, which
            is how callers skip cells with no support row.

    Returns:
        A list of :class:`CellPanel`, in first-appearance cell order.
        Empty when the frame is empty.
    """
    if len(sorted_df) == 0:
        return []
    if _CELL_RANK_COLUMN not in sorted_df.columns:
        raise ValueError(
            "frame is not panel-sorted; call sort_for_panels() first",
        )

    max_cells = max(int(max_cells_per_panel), 1)
    ranks = sorted_df[_CELL_RANK_COLUMN].to_numpy()
    cells = sorted_df[cell_col].to_numpy()
    # Keep the frame's own datetime resolution: it flows through to any
    # emitted timestamp column, and the byte signatures below only need
    # to be comparable within this call.
    dates = sorted_df[date_col].to_numpy()

    # Rows are grouped by cell after sorting, so cell extents are contiguous.
    starts = np.flatnonzero(np.r_[True, ranks[1:] != ranks[:-1]])
    ends = np.r_[starts[1:], len(ranks)]
    cell_ids = cells[starts]

    if keep_cells is not None:
        missing = [c for c in cell_ids if c not in keep_cells]
        if missing:
            logger.warning(
                "No support for %d cell(s) (e.g. %s); skipping them",
                len(missing), missing[0],
            )

    # Group cells by the byte signature of their date vector; cells that
    # share a signature can share a panel.
    groups: dict[bytes, list[int]] = {}
    for i, (lo, hi) in enumerate(zip(starts, ends, strict=True)):
        if keep_cells is not None and cell_ids[i] not in keep_cells:
            continue
        groups.setdefault(dates[lo:hi].tobytes(), []).append(i)

    panels: list[CellPanel] = []
    for members in groups.values():
        for chunk_start in range(0, len(members), max_cells):
            chunk = members[chunk_start : chunk_start + max_cells]
            lo = starts[chunk]
            n_days = int(ends[chunk[0]] - lo[0])
            row_index = lo[:, None] + np.arange(n_days, dtype=np.int64)[None, :]
            panels.append(
                CellPanel(
                    cells=cell_ids[chunk],
                    row_index=row_index,
                    dates=pd.DatetimeIndex(dates[lo[0] : lo[0] + n_days]),
                    cell_rank=ranks[lo],
                )
            )
    return panels


def restore_panel_order(
    result: pd.DataFrame,
    *,
    rank_col: str = _CELL_RANK_COLUMN,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Sort a concatenated multi-panel result back to canonical order.

    Panels are emitted grouped by date signature, so when ragged coverage
    produces more than one panel the concatenation interleaves cells
    differently from a per-cell loop. Sorting on (first-appearance rank,
    time) restores the order such a loop would have produced. The rank
    column is dropped on the way out.

    A single-panel run needs no reordering; callers should skip this.
    """
    order = np.lexsort((result[time_col].to_numpy(), result[rank_col].to_numpy()))
    return result.iloc[order].reset_index(drop=True).drop(columns=[rank_col])
