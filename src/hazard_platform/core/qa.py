"""Table-level QA validation framework (Level 1G).

Every foundation, hazard, and feature table written to Unity Catalog
should pass through ``run_qa_suite`` before publication. The framework
exposes small composable check callables and an aggregator that returns
a structured :class:`QASuiteResult`.

Each check returns a :class:`QAResult` describing pass/fail, fail count,
example offending values, and a human-readable message. Failures are not
exceptions by default — callers decide whether to raise
:class:`hazard_platform.core.exceptions.QAValidationError` based on
severity policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from hazard_platform.core.constants import (
    CANONICAL_STORAGE_CRS,
    DEFAULT_MAX_NULL_FRACTION,
)


@dataclass
class QAResult:
    """Outcome of a single QA check."""

    name: str
    passed: bool
    fail_count: int
    fail_examples: list = field(default_factory=list)
    message: str = ""
    severity: str = "error"  # "error" or "warning"


@dataclass
class QASuiteResult:
    """Aggregated outcome of a suite of QA checks."""

    table_name: str
    n_rows: int
    results: list[QAResult]

    @property
    def passed(self) -> bool:
        return all(r.passed or r.severity == "warning" for r in self.results)

    @property
    def failed_check_names(self) -> list[str]:
        return [r.name for r in self.results if not r.passed and r.severity != "warning"]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "table": self.table_name,
                    "check": r.name,
                    "passed": r.passed,
                    "severity": r.severity,
                    "fail_count": r.fail_count,
                    "message": r.message,
                }
                for r in self.results
            ]
        )


# --------------------------------------------------------------- atomic checks


def check_required_columns(
    df: pd.DataFrame, required: Sequence[str], *, name: str = "required_columns",
) -> QAResult:
    missing = [c for c in required if c not in df.columns]
    return QAResult(
        name=name,
        passed=not missing,
        fail_count=len(missing),
        fail_examples=missing,
        message=("ok" if not missing else f"missing columns: {missing}"),
    )


def check_no_duplicate_keys(
    df: pd.DataFrame, keys: Sequence[str], *, name: str = "no_duplicate_keys",
) -> QAResult:
    if not keys or any(k not in df.columns for k in keys):
        return QAResult(name=name, passed=False, fail_count=0,
                        message=f"key columns {keys} not all present")
    dup_mask = df.duplicated(subset=list(keys), keep=False)
    n = int(dup_mask.sum())
    examples = df.loc[dup_mask, list(keys)].head(5).to_dict(orient="records") if n else []
    return QAResult(
        name=name, passed=(n == 0), fail_count=n, fail_examples=examples,
        message=("ok" if n == 0 else f"{n} duplicate rows on keys {keys}"),
    )


def check_value_range(
    df: pd.DataFrame,
    column: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    name: str | None = None,
    severity: str = "error",
) -> QAResult:
    check_name = name or f"value_range_{column}"
    if column not in df.columns:
        return QAResult(name=check_name, passed=False, fail_count=0,
                        message=f"column {column} not present", severity=severity)
    series = pd.to_numeric(df[column], errors="coerce")
    bad = pd.Series(False, index=df.index)
    if lo is not None:
        bad = bad | (series < lo)
    if hi is not None:
        bad = bad | (series > hi)
    bad = bad & series.notna()
    n = int(bad.sum())
    examples = series[bad].head(5).tolist() if n else []
    return QAResult(
        name=check_name,
        passed=(n == 0),
        fail_count=n,
        fail_examples=examples,
        message=("ok" if n == 0 else f"{n} values outside [{lo}, {hi}]"),
        severity=severity,
    )


def check_null_fraction(
    df: pd.DataFrame,
    column: str,
    *,
    max_null_fraction: float = DEFAULT_MAX_NULL_FRACTION,
    name: str | None = None,
    severity: str = "error",
) -> QAResult:
    check_name = name or f"null_fraction_{column}"
    if column not in df.columns:
        return QAResult(name=check_name, passed=False, fail_count=0,
                        message=f"column {column} not present", severity=severity)
    n_total = max(1, len(df))
    null_frac = float(df[column].isna().sum()) / n_total
    passed = null_frac <= max_null_fraction
    return QAResult(
        name=check_name,
        passed=passed,
        fail_count=int(df[column].isna().sum()),
        fail_examples=[],
        message=(
            f"null_fraction={null_frac:.3f} (limit {max_null_fraction})"
        ),
        severity=severity,
    )


def check_canonical_crs(
    df: pd.DataFrame,
    *,
    column: str = "canonical_crs",
    expected: str = CANONICAL_STORAGE_CRS,
    name: str = "canonical_crs",
) -> QAResult:
    if column not in df.columns:
        return QAResult(name=name, passed=False, fail_count=0,
                        message=f"column {column} not present")
    bad = df[column] != expected
    n = int(bad.sum())
    examples = df.loc[bad, column].drop_duplicates().head(5).tolist() if n else []
    return QAResult(
        name=name, passed=(n == 0), fail_count=n, fail_examples=examples,
        message=("ok" if n == 0 else f"{n} rows have non-canonical CRS"),
    )


def check_mode_in_set(
    df: pd.DataFrame,
    *,
    valid_modes: Iterable[str],
    column: str = "mode",
    name: str = "mode_in_set",
) -> QAResult:
    if column not in df.columns:
        return QAResult(name=name, passed=False, fail_count=0,
                        message=f"column {column} not present")
    valid = set(valid_modes)
    bad = ~df[column].isin(valid)
    n = int(bad.sum())
    examples = df.loc[bad, column].drop_duplicates().head(5).tolist() if n else []
    return QAResult(
        name=name, passed=(n == 0), fail_count=n, fail_examples=examples,
        message=("ok" if n == 0 else f"{n} rows have unexpected mode value"),
    )


def check_provenance_envelope(
    df: pd.DataFrame, *, name: str = "provenance_envelope",
) -> QAResult:
    """Ensure the canonical metadata envelope columns are present."""
    required = [
        "run_id", "model_version", "config_version", "processing_timestamp",
        "quality_flag", "source_forcing", "canonical_crs", "mode",
    ]
    return check_required_columns(df, required, name=name)


# --------------------------------------------------------------- suite runner


CheckCallable = Callable[[pd.DataFrame], QAResult]


def run_qa_suite(
    df: pd.DataFrame,
    checks: Sequence[CheckCallable],
    *,
    table_name: str,
) -> QASuiteResult:
    """Run a list of zero-arg-on-df check callables against ``df``.

    Wrap parameterized checks with ``functools.partial`` so the suite
    runner only needs ``(df) -> QAResult``.
    """
    results = [chk(df) for chk in checks]
    return QASuiteResult(table_name=table_name, n_rows=len(df), results=results)
