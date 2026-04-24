"""Validation for wet snow accretion precursor tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SnowValidationResult:
    check_name: str; passed: bool; message: str

@dataclass
class SnowValidationReport:
    table_name: str; results: list[SnowValidationResult] = field(default_factory=list); row_count: int = 0
    @property
    def passed(self) -> bool: return all(r.passed for r in self.results)
    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.table_name}: {p}/{len(self.results)}, {self.row_count} rows"


def _nonneg(df: pd.DataFrame, col: str) -> SnowValidationResult:
    if col not in df.columns: return SnowValidationResult(f"nonneg_{col}", False, "missing")
    neg = (df[col].dropna() < 0).sum()
    return SnowValidationResult(f"nonneg_{col}", neg == 0, f"{neg} neg" if neg else "OK")


def _range(df: pd.DataFrame, col: str, lo: float, hi: float) -> SnowValidationResult:
    if col not in df.columns: return SnowValidationResult(f"range_{col}", False, "missing")
    v = df[col].dropna(); below = (v < lo).sum(); above = (v > hi).sum()
    return SnowValidationResult(f"range_{col}", below == 0 and above == 0, f"{below} below, {above} above" if below or above else "OK")


def run_snow_support_validation(tables: dict[str, pd.DataFrame]) -> list[SnowValidationReport]:
    rules = {
        "precipitation_mm": [("nonneg",)], "radiation_wm2": [("nonneg",)],
        "relative_humidity_mean_pct": [("range", 0, 100)], "wind_speed_mps": [("nonneg",)],
        "wet_snow_temp_band": [("range", 0, 1)], "snow_fraction": [("range", 0, 1)],
        "sticking_efficiency": [("range", 0, 1)], "wetness_retention": [("range", 0, 1)],
        "radial_snow_baseline": [("range", 0, 1)], "wet_snow_precip_mm": [("nonneg",)],
    }
    reports = []
    for name, df in tables.items():
        report = SnowValidationReport(table_name=name, row_count=len(df))
        for col, checks in rules.items():
            if col in df.columns:
                for c in checks:
                    if c[0] == "nonneg": report.results.append(_nonneg(df, col))
                    elif c[0] == "range": report.results.append(_range(df, col, c[1], c[2]))
        logger.info(report.summary); reports.append(report)
    return reports
