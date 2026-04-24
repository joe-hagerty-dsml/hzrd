"""Validation checks for thermal stress precursor tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ThermalValidationResult:
    """Result of a thermal validation check."""
    check_name: str
    passed: bool
    message: str


@dataclass
class ThermalValidationReport:
    """Aggregated thermal validation report."""
    table_name: str
    results: list[ThermalValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.table_name}: {p}/{len(self.results)} checks, {self.row_count} rows"


def validate_tmin_leq_tmax(df: pd.DataFrame) -> ThermalValidationResult:
    """Validate Tmin <= Tmax."""
    if "temperature_min_c" not in df.columns or "temperature_max_c" not in df.columns:
        return ThermalValidationResult("tmin_leq_tmax", True, "Columns not present, skipping")
    violations = (df["temperature_min_c"] > df["temperature_max_c"]).sum()
    return ThermalValidationResult(
        "tmin_leq_tmax", violations == 0,
        f"{violations} rows where Tmin > Tmax" if violations else "All Tmin <= Tmax",
    )


def validate_nonneg(df: pd.DataFrame, col: str) -> ThermalValidationResult:
    """Validate a column has no negative values."""
    if col not in df.columns:
        return ThermalValidationResult(f"nonneg_{col}", False, f"Column '{col}' not found")
    neg = (df[col].dropna() < 0).sum()
    return ThermalValidationResult(
        f"nonneg_{col}", neg == 0,
        f"{col}: {neg} negative values" if neg else f"{col}: all non-negative",
    )


def validate_range(df: pd.DataFrame, col: str, lo: float, hi: float) -> ThermalValidationResult:
    """Validate column within [lo, hi]."""
    if col not in df.columns:
        return ThermalValidationResult(f"range_{col}", False, f"Column '{col}' not found")
    vals = df[col].dropna()
    below = (vals < lo).sum()
    above = (vals > hi).sum()
    passed = below == 0 and above == 0
    return ThermalValidationResult(
        f"range_{col}", passed,
        f"{col}: {below} below {lo}, {above} above {hi}" if not passed else f"{col}: all in [{lo}, {hi}]",
    )


def validate_no_inf(df: pd.DataFrame, col: str) -> ThermalValidationResult:
    """Validate no infinities."""
    if col not in df.columns:
        return ThermalValidationResult(f"no_inf_{col}", False, f"Column '{col}' not found")
    inf_count = np.isinf(df[col].dropna().values).sum()
    return ThermalValidationResult(
        f"no_inf_{col}", inf_count == 0,
        f"{col}: {inf_count} infinities" if inf_count else f"{col}: no infinities",
    )


def run_thermal_support_validation(
    tables: dict[str, pd.DataFrame],
) -> list[ThermalValidationReport]:
    """Run validation on all thermal support tables."""
    reports = []
    rules: dict[str, list] = {
        "temperature_min_c": [("range", (-60, 60))],
        "temperature_max_c": [("range", (-60, 60))],
        "temperature_mean_c": [("range", (-60, 60))],
        "radiation_wm2": [("nonneg", None)],
        "relative_humidity_mean_pct": [("range", (0, 100))],
        "relative_humidity_min_pct": [("range", (0, 100))],
        "relative_humidity_max_pct": [("range", (0, 100))],
        "vpd_kpa": [("nonneg", None)],
        "diurnal_range_c": [("nonneg", None)],
        "hdd": [("nonneg", None)],
        "cdd": [("nonneg", None)],
        "solar_thermal_loading_index": [("range", (0, 1))],
        "thermal_favorability_index": [("range", (0, 1))],
    }

    for name, df in tables.items():
        report = ThermalValidationReport(table_name=name, row_count=len(df))

        if "temperature_min_c" in df.columns and "temperature_max_c" in df.columns:
            report.results.append(validate_tmin_leq_tmax(df))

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
