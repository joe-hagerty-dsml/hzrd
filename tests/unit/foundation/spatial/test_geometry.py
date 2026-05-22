"""Tests for foundation.spatial.geometry."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from hazard_platform.foundation.spatial.geometry import (
    is_valid,
    make_valid,
    repair_geometry_series,
    validity_reason,
)


@pytest.mark.unit
def test_is_valid_returns_bool_for_valid_polygon() -> None:
    p = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert is_valid(p) is True


@pytest.mark.unit
def test_is_valid_false_for_self_intersecting() -> None:
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
    assert is_valid(bowtie) is False


@pytest.mark.unit
def test_make_valid_returns_valid_geometry() -> None:
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
    repaired = make_valid(bowtie)
    assert repaired.is_valid


@pytest.mark.unit
def test_make_valid_is_idempotent_for_valid_input() -> None:
    p = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert make_valid(p) is p


@pytest.mark.unit
def test_validity_reason_returns_string() -> None:
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
    reason = validity_reason(bowtie)
    assert isinstance(reason, str)
    assert "Self" in reason or "Ring" in reason


@pytest.mark.unit
def test_repair_geometry_series_reports_invalid_count() -> None:
    good = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
    repaired, n_invalid = repair_geometry_series([good, bowtie, good])
    assert n_invalid == 1
    assert len(repaired) == 3
    assert all(g.is_valid for g in repaired)
