"""QA mask helpers.

Operate on a long-format observation frame carrying ``<kind>_flag`` columns
(``cloud_flag`` / ``snow_flag`` / ``water_flag``, 1 = affected). Masking sets
the affected ``value_col`` entries to NaN so that downstream compositing /
gap-fill / fusion treats them as missing, rather than dropping rows (the row's
flags and provenance are preserved).

Sensor-specific QA-band decoding (MODIS state_1km bits, Landsat QA_PIXEL,
Sentinel-2 SCL) is upstream of this module: those decoders set the boolean
``*_flag`` columns this layer consumes. The ``sensor`` kwarg is accepted for
forward-compatibility / logging but the masking is flag-driven.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _apply_flag_mask(
    data: pd.DataFrame, *, flag_col: str, value_col: str
) -> pd.DataFrame:
    if flag_col not in data.columns:
        return data.copy()
    out = data.copy()
    masked = out[flag_col].fillna(0).astype(int) == 1
    out.loc[masked, value_col] = np.nan
    return out


def apply_cloud_mask(
    data: pd.DataFrame, *, sensor: str | None = None, value_col: str = "observation_value"
) -> pd.DataFrame:
    """NaN out cloud-flagged observations (``cloud_flag == 1``)."""
    return _apply_flag_mask(data, flag_col="cloud_flag", value_col=value_col)


def apply_snow_mask(
    data: pd.DataFrame, *, sensor: str | None = None, value_col: str = "observation_value"
) -> pd.DataFrame:
    """NaN out snow-flagged observations (``snow_flag == 1``)."""
    return _apply_flag_mask(data, flag_col="snow_flag", value_col=value_col)


def apply_water_mask(
    data: pd.DataFrame, *, sensor: str | None = None, value_col: str = "observation_value"
) -> pd.DataFrame:
    """NaN out water-flagged observations (``water_flag == 1``)."""
    return _apply_flag_mask(data, flag_col="water_flag", value_col=value_col)


_MASK_FUNCS = {"cloud": apply_cloud_mask, "snow": apply_snow_mask, "water": apply_water_mask}


def apply_qa_masks(
    data: pd.DataFrame,
    *,
    masks: tuple[str, ...] = ("cloud", "snow", "water"),
    value_col: str = "observation_value",
) -> pd.DataFrame:
    """Apply each named mask in turn; unknown mask kinds raise ``ValueError``."""
    out = data
    for kind in masks:
        if kind not in _MASK_FUNCS:
            raise ValueError(f"unknown mask kind {kind!r}; valid: {tuple(_MASK_FUNCS)}")
        out = _MASK_FUNCS[kind](out, value_col=value_col)
    return out
