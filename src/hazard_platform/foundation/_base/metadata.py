"""Canonical metadata helpers shared by every foundation engine.

Every foundation output row carries a consistent spatial / temporal /
metadata envelope. :func:`canonical_metadata_columns` returns the envelope as
a dict of columns ready to splice into a pandas DataFrame constructor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CANONICAL_MODE_HISTORICAL = "historical"
CANONICAL_MODE_SHORT_TERM = "short_term"
CANONICAL_MODE_MEDIUM_TERM = "medium_term"
CANONICAL_MODE_LONG_TERM = "long_term"

VALID_MODES = frozenset(
    [
        CANONICAL_MODE_HISTORICAL,
        CANONICAL_MODE_SHORT_TERM,
        CANONICAL_MODE_MEDIUM_TERM,
        CANONICAL_MODE_LONG_TERM,
    ]
)


def canonical_metadata_columns(
    n_rows: int,
    *,
    run_id: str,
    model_version: str,
    config_version: str,
    source_forcing: str,
    processing_timestamp: pd.Timestamp | None = None,
    mode: str = CANONICAL_MODE_HISTORICAL,
    quality_flag: str = "ok",
    canonical_crs: str = "EPSG:4326",
) -> dict[str, Any]:
    """Return constant-valued metadata/envelope columns for a foundation table.

    Args:
        n_rows: Number of rows in the destination DataFrame.
        run_id: Per-invocation UUID.
        model_version: Engine semver.
        config_version: Hash or semver of the config that was applied.
        source_forcing: Provenance label (e.g., ``"silver"``, ``"hrrr"``).
        processing_timestamp: Write-time stamp; defaults to ``pd.Timestamp.utcnow()``.
        mode: One of ``VALID_MODES``; defaults to ``historical``.
        quality_flag: QC flag string.
        canonical_crs: Canonical CRS string (default EPSG:4326).

    Returns:
        Dict of column name to scalar (broadcastable) or ``np.ndarray`` of length
        ``n_rows`` suitable for constructing a pandas DataFrame.

    Raises:
        ValueError: If ``mode`` is not in :data:`VALID_MODES`.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}; got {mode!r}")
    if processing_timestamp is None:
        processing_timestamp = pd.Timestamp.now("UTC")

    nat = np.datetime64("NaT")
    return {
        "canonical_crs": canonical_crs,
        "forecast_issue_time": np.full(n_rows, nat, dtype="datetime64[ns]"),
        "forecast_valid_time": np.full(n_rows, nat, dtype="datetime64[ns]"),
        "forecast_horizon_hours": np.full(n_rows, np.nan),
        "mode": mode,
        "scenario_type": np.array([None] * n_rows, dtype=object),
        "ensemble_member": np.full(n_rows, np.nan),
        "source_forcing": source_forcing,
        "quality_flag": quality_flag,
        "model_version": model_version,
        "config_version": config_version,
        "run_id": run_id,
        "processing_timestamp": processing_timestamp,
    }
