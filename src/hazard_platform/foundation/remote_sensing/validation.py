"""Validation helpers for remote sensing inputs."""

from __future__ import annotations

import pandas as pd

REQUIRED_OBSERVATION_COLS = (
    "h3_index_res9",
    "date",
    "variable",
    "source_sensor",
    "source_product",
    "observation_value",
    "observation_confidence",
)

_FLAG_COLS = ("cloud_flag", "snow_flag", "water_flag", "interpolation_flag")


def validate_observation_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a canonical observation frame; return it unchanged when valid.

    Checks required columns, that present flag columns are 0/1, and that
    ``observation_confidence`` lies in ``[0, 1]``.

    Raises:
        ValueError: on the first violated invariant.
    """
    missing = [c for c in REQUIRED_OBSERVATION_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"observation frame missing required columns: {missing}")
    if len(df) == 0:
        return df

    for flag in _FLAG_COLS:
        if flag in df.columns:
            bad = ~df[flag].dropna().isin([0, 1])
            if bad.any():
                raise ValueError(f"{flag} must be 0/1; found other values")

    conf = df["observation_confidence"].dropna()
    if ((conf < 0) | (conf > 1)).any():
        raise ValueError("observation_confidence must be within [0, 1]")
    return df
