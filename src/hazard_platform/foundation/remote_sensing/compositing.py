"""Temporal compositing (skeleton)."""

from __future__ import annotations


def composite_daily(data):
    raise NotImplementedError("foundation/remote_sensing/compositing.composite_daily: TODO")


def composite_window(data, *, window: str, method: str):
    """Composite to ``window`` (e.g., '3d', '8d', '30d') with ``method``.

    method one of: ``mean``, ``median``, ``max_value``, ``nearest_date``.
    """
    raise NotImplementedError("foundation/remote_sensing/compositing.composite_window: TODO")
