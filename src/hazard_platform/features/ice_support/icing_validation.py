"""Validation checks for ice accretion precursor tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class IcingValidationResult:
    check_name: str
    passed: bool
    message: str


@dataclass
class IcingValidationReport:
    table_name: str
    results: list[IcingValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.table_name}: {p}/{len(self.results)} checks, {self.row_count} rows"


def validate_nonneg(df: pd.DataFrame, col: str) -> IcingValidationResult:
    if col not in df.columns:
        return IcingValidationResult(f"nonneg_{col}", False, f"Column '{col}' not found")
    neg = (df[col].dropna() < 0).sum()
    return IcingValidationResult(f"nonneg_{col}", neg == 0,
                                  f"{col}: {neg} negative" if neg else f"{col}: OK")


def validate_range(df: pd.DataFrame, col: str, lo: float, hi: float) -> IcingValidationResult:
    if col not in df.columns:
        return IcingValidationResult(f"range_{col}", False, f"Column '{col}' not found")
    vals = df[col].dropna()
    below, above = (vals < lo).sum(), (vals > hi).sum()
    passed = below == 0 and above == 0
    return IcingValidationResult(f"range_{col}", passed,
                                  f"{col}: {below} below {lo}, {above} above {hi}" if not passed else f"{col}: OK")


def validate_no_inf(df: pd.DataFrame, col: str) -> IcingValidationResult:
    if col not in df.columns:
        return IcingValidationResult(f"no_inf_{col}", False, f"Column '{col}' not found")
    inf_count = np.isinf(df[col].dropna().values).sum()
    return IcingValidationResult(f"no_inf_{col}", inf_count == 0,
                                  f"{col}: {inf_count} inf" if inf_count else f"{col}: OK")


def run_icing_support_validation(tables: dict[str, pd.DataFrame]) -> list[IcingValidationReport]:
    rules: dict[str, list] = {
        "temperature_min_c": [("range", (-60, 60))],
        "temperature_max_c": [("range", (-60, 60))],
        "temperature_mean_c": [("range", (-60, 60))],
        "precipitation_mm": [("nonneg", None)],
        "relative_humidity_mean_pct": [("range", (0, 100))],
        "wind_speed_mps": [("nonneg", None)],
        "freezing_opportunity": [("range", (0, 1))],
        "near_freezing_precip_mm": [("nonneg", None)],
        "wetness_retention_index": [("range", (0, 1))],
        "icing_efficiency": [("range", (0, 1))],
        "liquid_equivalent_mm": [("nonneg", None)],
        "icing_baseline_index": [("range", (0, 1))],
        "rain_fraction": [("range", (0, 1))],
        "snow_fraction": [("range", (0, 1))],
    }
    reports = []
    for name, df in tables.items():
        report = IcingValidationReport(table_name=name, row_count=len(df))
        for col, checks in rules.items():
            if col in df.columns:
                for ct, params in checks:
                    if ct == "nonneg":
                        report.results.append(validate_nonneg(df, col))
                        report.results.append(validate_no_inf(df, col))
                    elif ct == "range":
                        lo, hi = params
                        report.results.append(validate_range(df, col, lo, hi))
                        report.results.append(validate_no_inf(df, col))
        logger.info(report.summary)
        reports.append(report)
    return reports
