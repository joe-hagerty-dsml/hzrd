"""Validation framework for wind support data."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class WindValidationResult:
    """Result of a single wind validation check."""

    check_name: str
    passed: bool
    message: str


@dataclass
class WindValidationReport:
    """Aggregated wind validation report for one table."""

    table_name: str
    results: list[WindValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        """Whether all checks passed."""
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        """Human-readable summary."""
        n_pass = sum(1 for r in self.results if r.passed)
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {self.table_name}: "
            f"{n_pass}/{len(self.results)} checks, {self.row_count} rows"
        )


def validate_nonneg(df: pd.DataFrame, col: str) -> WindValidationResult:
    """Validate that a column has no negative values."""
    if col not in df.columns:
        return WindValidationResult(f"nonneg_{col}", False, f"Column '{col}' not found")
    neg = (df[col].dropna() < 0).sum()
    return WindValidationResult(
        f"nonneg_{col}",
        neg == 0,
        f"{col}: {neg} negative" if neg else f"{col}: OK",
    )


def validate_range(
    df: pd.DataFrame, col: str, lo: float, hi: float,
) -> WindValidationResult:
    """Validate that a column falls within [lo, hi]."""
    if col not in df.columns:
        return WindValidationResult(f"range_{col}", False, f"Column '{col}' not found")
    vals = df[col].dropna()
    below = (vals < lo).sum()
    above = (vals > hi).sum()
    passed = below == 0 and above == 0
    return WindValidationResult(
        f"range_{col}",
        passed,
        f"{col}: {below} below {lo}, {above} above {hi}" if not passed else f"{col}: OK",
    )


def validate_no_inf(df: pd.DataFrame, col: str) -> WindValidationResult:
    """Validate that a column contains no infinities."""
    if col not in df.columns:
        return WindValidationResult(f"no_inf_{col}", False, f"Column '{col}' not found")
    inf_count = np.isinf(df[col].dropna().values).sum()
    return WindValidationResult(
        f"no_inf_{col}",
        inf_count == 0,
        f"{col}: {inf_count} inf" if inf_count else f"{col}: OK",
    )


def run_wind_support_validation(
    tables: dict[str, pd.DataFrame],
) -> list[WindValidationReport]:
    """Run validation on all wind support tables.

    Args:
        tables: Dict mapping table name to DataFrame.

    Returns:
        List of validation reports.
    """
    rules: dict[str, list] = {
        "wind_speed_mps": [("nonneg", None)],
        "wind_direction_deg": [("range", (0, 360))],
        "gust_speed_mps": [("nonneg", None)],
        "z0_m": [("range", (0.001, 3.0))],
        "marine_exposure": [("range", (0, 1))],
        "gust_factor": [("range", (1.0, 3.0))],
        "distance_to_coast_km": [("nonneg", None)],
        "measurement_height_m": [("nonneg", None)],
        "mean_speed_mps": [("nonneg", None)],
        "p50_speed_mps": [("nonneg", None)],
        "p75_speed_mps": [("nonneg", None)],
        "p90_speed_mps": [("nonneg", None)],
        "p95_speed_mps": [("nonneg", None)],
        "p99_speed_mps": [("nonneg", None)],
        "dominant_direction_deg": [("range", (0, 360))],
        "direction_std_deg": [("nonneg", None)],
        "forecast_speed_mps": [("nonneg", None)],
        "forecast_direction_deg": [("range", (0, 360))],
        "forecast_gust_mps": [("nonneg", None)],
    }

    reports: list[WindValidationReport] = []

    for name, df in tables.items():
        report = WindValidationReport(table_name=name, row_count=len(df))

        for col, checks in rules.items():
            if col in df.columns:
                for check_type, params in checks:
                    if check_type == "nonneg":
                        report.results.append(validate_nonneg(df, col))
                        report.results.append(validate_no_inf(df, col))
                    elif check_type == "range":
                        lo, hi = params
                        report.results.append(validate_range(df, col, lo, hi))
                        report.results.append(validate_no_inf(df, col))

        logger.info(report.summary)
        reports.append(report)

    return reports
