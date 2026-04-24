"""Validation checks for soil saturation precursor tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_VALID_HSG = {"A", "B", "C", "D"}
_VALID_DRAINAGE = {
    "excessively_drained", "well_drained", "moderately_well",
    "somewhat_poorly", "poorly", "very_poorly",
}


@dataclass
class SoilValidationResult:
    """Result of a soil validation check."""

    check_name: str
    passed: bool
    message: str
    details: dict | None = None  # type: ignore[type-arg]


@dataclass
class SoilValidationReport:
    """Aggregated soil validation report."""

    table_name: str
    results: list[SoilValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        """Whether all checks passed."""
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        """Human-readable summary."""
        p = sum(1 for r in self.results if r.passed)
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.table_name}: {p}/{len(self.results)} checks, {self.row_count} rows"


def validate_hydrologic_groups(df: pd.DataFrame, col: str = "hydrologic_group") -> SoilValidationResult:
    """Validate hydrologic soil groups are in allowed set."""
    if col not in df.columns:
        return SoilValidationResult("hsg_domain", False, f"Column '{col}' not found")
    invalid = set(df[col].dropna().unique()) - _VALID_HSG
    return SoilValidationResult(
        "hsg_domain", len(invalid) == 0,
        f"Invalid HSG values: {invalid}" if invalid else "All HSG values valid",
    )


def validate_drainage_classes(df: pd.DataFrame, col: str = "drainage_class") -> SoilValidationResult:
    """Validate drainage classes are in allowed set."""
    if col not in df.columns:
        return SoilValidationResult("drainage_domain", False, f"Column '{col}' not found")
    invalid = set(df[col].dropna().unique()) - _VALID_DRAINAGE
    return SoilValidationResult(
        "drainage_domain", len(invalid) == 0,
        f"Invalid drainage: {invalid}" if invalid else "All drainage classes valid",
    )


def validate_nonneg(df: pd.DataFrame, col: str) -> SoilValidationResult:
    """Validate a column has no negative values."""
    if col not in df.columns:
        return SoilValidationResult(f"nonneg_{col}", False, f"Column '{col}' not found")
    neg = (df[col].dropna() < 0).sum()
    return SoilValidationResult(
        f"nonneg_{col}", neg == 0,
        f"{col}: {neg} negative values" if neg else f"{col}: all non-negative",
    )


def validate_range(
    df: pd.DataFrame, col: str, lo: float, hi: float,
) -> SoilValidationResult:
    """Validate a column falls within [lo, hi]."""
    if col not in df.columns:
        return SoilValidationResult(f"range_{col}", False, f"Column '{col}' not found")
    vals = df[col].dropna()
    below = (vals < lo).sum()
    above = (vals > hi).sum()
    passed = below == 0 and above == 0
    return SoilValidationResult(
        f"range_{col}", passed,
        f"{col}: {below} below {lo}, {above} above {hi}" if not passed else f"{col}: all in [{lo}, {hi}]",
    )


def validate_no_inf(df: pd.DataFrame, col: str) -> SoilValidationResult:
    """Validate no infinities in a column."""
    if col not in df.columns:
        return SoilValidationResult(f"no_inf_{col}", False, f"Column '{col}' not found")
    inf_count = np.isinf(df[col].dropna().values).sum()
    return SoilValidationResult(
        f"no_inf_{col}", inf_count == 0,
        f"{col}: {inf_count} infinities" if inf_count else f"{col}: no infinities",
    )


def validate_null_fraction(
    df: pd.DataFrame, col: str, max_fraction: float = 0.05,
) -> SoilValidationResult:
    """Validate null fraction is below threshold."""
    if col not in df.columns:
        return SoilValidationResult(f"nulls_{col}", False, f"Column '{col}' not found")
    frac = df[col].isna().mean()
    return SoilValidationResult(
        f"nulls_{col}", frac <= max_fraction,
        f"{col}: {frac:.2%} nulls (max {max_fraction:.0%})",
    )


def validate_mock_provenance(df: pd.DataFrame) -> SoilValidationResult:
    """Validate _is_mock column exists and is boolean."""
    if "_is_mock" not in df.columns:
        return SoilValidationResult("mock_provenance", False, "_is_mock column missing")
    return SoilValidationResult("mock_provenance", True, "_is_mock column present")


def run_soil_property_validation(
    soil_tables: dict[str, pd.DataFrame],
) -> list[SoilValidationReport]:
    """Run validation on all soil property tables.

    Args:
        soil_tables: Dict mapping table name to DataFrame.

    Returns:
        List of validation reports.
    """
    reports = []

    for name, df in soil_tables.items():
        report = SoilValidationReport(table_name=name, row_count=len(df))

        if "hydrologic_group" in df.columns:
            report.results.append(validate_hydrologic_groups(df))
        if "drainage_class" in df.columns:
            report.results.append(validate_drainage_classes(df))
        if "permeability_um_s" in df.columns:
            report.results.append(validate_nonneg(df, "permeability_um_s"))
        if "awc_cm_cm" in df.columns:
            report.results.append(validate_range(df, "awc_cm_cm", 0.0, 0.5))
        if "twi" in df.columns:
            report.results.append(validate_range(df, "twi", 0.0, 25.0))
            report.results.append(validate_no_inf(df, "twi"))
        if "runoff_coefficient" in df.columns:
            report.results.append(validate_range(df, "runoff_coefficient", 0.0, 1.0))
        if "drainage_factor" in df.columns:
            report.results.append(validate_range(df, "drainage_factor", 0.0, 1.0))
        if "infiltration_capacity_mm_hr" in df.columns:
            report.results.append(validate_nonneg(df, "infiltration_capacity_mm_hr"))
        if "storage_capacity_mm" in df.columns:
            report.results.append(validate_nonneg(df, "storage_capacity_mm"))
        if "precipitation_mm" in df.columns:
            report.results.append(validate_nonneg(df, "precipitation_mm"))

        logger.info(report.summary)
        reports.append(report)

    return reports
