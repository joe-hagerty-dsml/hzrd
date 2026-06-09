"""Tests for state code -> bounding box lookup + H3 resolution recommendation."""

from __future__ import annotations

import pytest

from hazard_platform.orchestration.state_bbox import (
    STATE_BBOXES,
    bbox_for_state,
    recommend_h3_resolution,
)


@pytest.mark.unit
def test_ri_is_present() -> None:
    ri = bbox_for_state("RI")
    assert ri.code == "RI"
    assert ri.fips == "44"
    assert ri.area_km2 == 3144
    assert ri.min_lat < ri.max_lat
    assert ri.min_lon < ri.max_lon


@pytest.mark.unit
def test_case_insensitive_lookup() -> None:
    assert bbox_for_state("ri") == bbox_for_state("RI")


@pytest.mark.unit
def test_unknown_state_raises() -> None:
    with pytest.raises(ValueError, match="unknown state"):
        bbox_for_state("ZZ")


@pytest.mark.unit
def test_recommend_h3_resolution_scales_with_area() -> None:
    # RI is tiny -> 70 m hex (res 10)
    assert recommend_h3_resolution(bbox_for_state("RI")) == 10
    # CA is largest -> res 7
    assert recommend_h3_resolution(bbox_for_state("CA")) == 7
    # Mid-size states fall in between, strictly between 7 and 10
    pa = recommend_h3_resolution(bbox_for_state("PA"))
    assert 7 <= pa <= 9


@pytest.mark.unit
def test_lower_48_plus_dc_present() -> None:
    # 48 contiguous states + DC.
    assert len(STATE_BBOXES) == 49


@pytest.mark.unit
def test_all_bboxes_within_conus() -> None:
    # Sanity: every bbox sits inside CONUS extent.
    for state in STATE_BBOXES.values():
        assert -125 < state.min_lon < -66, f"{state.code} min_lon"
        assert -125 < state.max_lon < -66, f"{state.code} max_lon"
        assert 24 < state.min_lat < 50, f"{state.code} min_lat"
        assert 24 < state.max_lat < 50, f"{state.code} max_lat"
