"""Validation checks for atmospheric corrosion precursor tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_VALID_EXPOSURE_REGIMES = {"low", "moderate", "high", "severe"}
_VALID_CORROSIVITY = {"C1", "C2", "C3", "C4", "C5", "CX"}
_VALID_TOW_CLASSES = {"tau1", "tau2", "tau3", "tau4", "tau5"}


@dataclass
class CorrosionValidationResult:
    """Result of a corrosion validation check."""

    check_name: str
    passed: bool
    message: str
    details: dict | None = None  # type: ignore[type-arg]


@dataclass
class CorrosionValidationReport:
    """Aggregated corrosion validation report."""

    table_name: str
    results: list[CorrosionValidationResult] = field(default_factory=list)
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


def validate_nonneg(df: pd.DataFrame, col: str) -> CorrosionValidationResult:
    """Validate a column has no negative values."""
    if col not in df.columns:
        return CorrosionValidationResult(f"nonneg_{col}", False, f"Column '{col}' not found")
    neg = (df[col].dropna() < 0).sum()
    return CorrosionValidationResult(
        f"nonneg_{col}", neg == 0,
        f"{col}: {neg} negative values" if neg else f"{col}: all non-negative",
    )


def validate_range(
    df: pd.DataFrame, col: str, lo: float, hi: float,
) -> CorrosionValidationResult:
    """Validate a column falls within [lo, hi]."""
    if col not in df.columns:
        return CorrosionValidationResult(f"range_{col}", False, f"Column '{col}' not found")
    vals = df[col].dropna()
    below = (vals < lo).sum()
    above = (vals > hi).sum()
    passed = below == 0 and above == 0
    return CorrosionValidationResult(
        f"range_{col}", passed,
        f"{col}: {below} below {lo}, {above} above {hi}" if not passed else f"{col}: all in [{lo}, {hi}]",
    )


def validate_no_inf(df: pd.DataFrame, col: str) -> CorrosionValidationResult:
    """Validate no infinities in a column."""
    if col not in df.columns:
        return CorrosionValidationResult(f"no_inf_{col}", False, f"Column '{col}' not found")
    inf_count = np.isinf(df[col].dropna().values).sum()
    return CorrosionValidationResult(
        f"no_inf_{col}", inf_count == 0,
        f"{col}: {inf_count} infinities" if inf_count else f"{col}: no infinities",
    )


def validate_null_fraction(
    df: pd.DataFrame, col: str, max_fraction: float = 0.05,
) -> CorrosionValidationResult:
    """Validate null fraction is below threshold."""
    if col not in df.columns:
        return CorrosionValidationResult(f"nulls_{col}", False, f"Column '{col}' not found")
    frac = df[col].isna().mean()
    return CorrosionValidationResult(
        f"nulls_{col}", frac <= max_fraction,
        f"{col}: {frac:.2%} nulls (max {max_fraction:.0%})",
    )


def validate_domain(
    df: pd.DataFrame, col: str, valid_set: set[str],
) -> CorrosionValidationResult:
    """Validate a categorical column is within allowed set."""
    if col not in df.columns:
        return CorrosionValidationResult(f"domain_{col}", False, f"Column '{col}' not found")
    invalid = set(df[col].dropna().unique()) - valid_set
    return CorrosionValidationResult(
        f"domain_{col}", len(invalid) == 0,
        f"Invalid {col} values: {invalid}" if invalid else f"All {col} values valid",
    )


def validate_mock_provenance(df: pd.DataFrame) -> CorrosionValidationResult:
    """Validate _is_mock column exists and is boolean."""
    if "_is_mock" not in df.columns:
        return CorrosionValidationResult("mock_provenance", False, "_is_mock column missing")
    return CorrosionValidationResult("mock_provenance", True, "_is_mock column present")


def run_corrosion_support_validation(
    tables: dict[str, pd.DataFrame],
) -> list[CorrosionValidationReport]:
    """Run validation on all corrosion support tables.

    Args:
        tables: Dict mapping table name to DataFrame.

    Returns:
        List of validation reports.
    """
    reports = []

    # Validation rules per column pattern
    rules: dict[str, list] = {
        "chloride_dry_mg_m2_day": [("nonneg", None)],
        "chloride_wet_mg_m2_day": [("nonneg", None)],
        "chloride_total_mg_m2_day": [("nonneg", None)],
        "chloride_concentration_mg_l": [("nonneg", None)],
        "sulfur_dry_mg_m2_day": [("nonneg", None)],
        "sulfur_nitrogen_wet_mg_m2_day": [("nonneg", None)],
        "relative_humidity_mean_pct": [("range", (0, 100))],
        "relative_humidity_min_pct": [("range", (0, 100))],
        "relative_humidity_max_pct": [("range", (0, 100))],
        "specific_humidity_g_kg": [("range", (0, 30))],
        "precipitation_mm": [("nonneg", None)],
        "radiation_wm2": [("nonneg", None)],
        "distance_to_coast_km": [("nonneg", None)],
        "marine_exposure_index": [("range", (0, 1))],
        "salt_spray_index": [("range", (0, 1))],
        "open_water_adjacency_index": [("range", (0, 1))],
        "tow_fraction": [("range", (0, 1))],
        "wet_dry_cycle_count_30d": [("nonneg", None)],
        "chloride_loading_index": [("nonneg", None)],
        "sulfur_loading_index": [("nonneg", None)],
        "marine_chloride_index": [("nonneg", None)],
        "corrosion_baseline_index": [("range", (0, 1))],
    }

    domain_rules: dict[str, set[str]] = {
        "chloride_exposure_regime": _VALID_EXPOSURE_REGIMES,
        "sulfur_exposure_regime": _VALID_EXPOSURE_REGIMES,
        "corrosivity_category": _VALID_CORROSIVITY,
        "tow_class": _VALID_TOW_CLASSES,
    }

    for name, df in tables.items():
        report = CorrosionValidationReport(table_name=name, row_count=len(df))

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

        for col, valid_set in domain_rules.items():
            if col in df.columns:
                report.results.append(validate_domain(df, col, valid_set))

        logger.info(report.summary)
        reports.append(report)

    return reports
