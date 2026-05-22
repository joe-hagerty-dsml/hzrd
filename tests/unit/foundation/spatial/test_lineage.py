"""Tests for foundation.spatial.lineage."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.spatial.lineage import LINEAGE_COLUMNS, stamp_lineage


@pytest.mark.unit
def test_stamp_lineage_appends_canonical_columns() -> None:
    df = pd.DataFrame({"x": [1, 2, 3]})
    out = stamp_lineage(
        df,
        source_crs="EPSG:4326",
        target_crs="EPSG:5070",
        resolution_m=4000.0,
        method="bilinear",
    )
    for col in LINEAGE_COLUMNS:
        assert col in out.columns
    assert (out["source_crs"] == "EPSG:4326").all()
    assert (out["target_crs"] == "EPSG:5070").all()
    assert (out["spatial_resolution_m"] == 4000.0).all()
    assert (out["transform_method"] == "bilinear").all()
    assert (out["spatial_quality_flag"] == "ok").all()


@pytest.mark.unit
def test_stamp_lineage_refuses_to_overwrite_by_default() -> None:
    df = pd.DataFrame({"x": [1], "source_crs": ["already_set"]})
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        stamp_lineage(
            df, source_crs="EPSG:4326", target_crs="EPSG:5070",
            resolution_m=4000.0, method="x",
        )


@pytest.mark.unit
def test_stamp_lineage_overwrite_allowed_when_explicit() -> None:
    df = pd.DataFrame({"x": [1], "source_crs": ["already_set"]})
    out = stamp_lineage(
        df, source_crs="EPSG:4326", target_crs="EPSG:5070",
        resolution_m=4000.0, method="x", overwrite=True,
    )
    assert (out["source_crs"] == "EPSG:4326").all()


@pytest.mark.unit
def test_stamp_lineage_does_not_modify_original_frame() -> None:
    df = pd.DataFrame({"x": [1, 2]})
    _ = stamp_lineage(
        df, source_crs="EPSG:4326", target_crs="EPSG:5070",
        resolution_m=4000.0, method="x",
    )
    assert "source_crs" not in df.columns  # original is untouched
