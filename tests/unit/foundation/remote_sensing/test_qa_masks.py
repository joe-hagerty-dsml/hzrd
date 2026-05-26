"""Tests for QA masking."""

from __future__ import annotations

import pandas as pd
import pytest

from hazard_platform.foundation.remote_sensing.qa_masks import (
    apply_cloud_mask,
    apply_qa_masks,
)


def _obs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_value": [0.5, 0.6, 0.7, 0.8],
            "cloud_flag": [0, 1, 0, 0],
            "snow_flag": [0, 0, 1, 0],
            "water_flag": [0, 0, 0, 1],
        }
    )


@pytest.mark.unit
def test_cloud_mask_nans_flagged_rows_only() -> None:
    out = apply_cloud_mask(_obs())
    assert pd.isna(out["observation_value"].iloc[1])
    assert out["observation_value"].iloc[0] == 0.5
    # Row count preserved (rows masked, not dropped).
    assert len(out) == 4


@pytest.mark.unit
def test_apply_all_masks_nans_each_kind() -> None:
    out = apply_qa_masks(_obs(), masks=("cloud", "snow", "water"))
    assert out["observation_value"].isna().sum() == 3
    assert out["observation_value"].iloc[0] == 0.5


@pytest.mark.unit
def test_missing_flag_column_is_noop() -> None:
    df = pd.DataFrame({"observation_value": [1.0, 2.0]})
    out = apply_cloud_mask(df)
    assert out["observation_value"].tolist() == [1.0, 2.0]


@pytest.mark.unit
def test_unknown_mask_kind_raises() -> None:
    with pytest.raises(ValueError, match="unknown mask kind"):
        apply_qa_masks(_obs(), masks=("aerosol",))
