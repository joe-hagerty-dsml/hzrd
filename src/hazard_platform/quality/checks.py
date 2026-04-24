"""Data quality validation checks for DataFrames."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)


@dataclass
class QualityCheckResult:
    """Result of a data quality check."""

    check_name: str
    passed: bool
    message: str
    details: dict | None = None  # type: ignore[type-arg]


@dataclass
class QualityReport:
    """Aggregated quality report for a table."""

    table_name: str
    layer: str
    results: list[QualityCheckResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        """Whether all checks passed."""
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        """Human-readable summary."""
        passed_count = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"[{status}] {self.table_name} ({self.layer}): "
            f"{passed_count}/{total} checks passed, {self.row_count} rows"
        )


def check_row_count(df: DataFrame, min_rows: int = 1) -> QualityCheckResult:
    """Check that a DataFrame has at least min_rows rows.

    Args:
        df: Spark DataFrame to check.
        min_rows: Minimum expected row count.

    Returns:
        QualityCheckResult indicating pass/fail.
    """
    count = df.count()
    return QualityCheckResult(
        check_name="row_count",
        passed=count >= min_rows,
        message=f"Row count: {count} (min: {min_rows})",
        details={"count": count, "min_rows": min_rows},
    )


def check_no_nulls(df: DataFrame, columns: list[str]) -> QualityCheckResult:
    """Check that specified columns contain no null values.

    Args:
        df: Spark DataFrame to check.
        columns: Column names that must not contain nulls.

    Returns:
        QualityCheckResult indicating pass/fail.
    """
    null_counts = {}
    for col in columns:
        if col in df.columns:
            null_count = df.filter(df[col].isNull()).count()
            if null_count > 0:
                null_counts[col] = null_count

    passed = len(null_counts) == 0
    message = f"No nulls in {columns}" if passed else f"Null values found: {null_counts}"

    return QualityCheckResult(
        check_name="no_nulls",
        passed=passed,
        message=message,
        details={"null_counts": null_counts},
    )


def check_value_range(
    df: DataFrame,
    column: str,
    min_val: float | None = None,
    max_val: float | None = None,
) -> QualityCheckResult:
    """Check that values in a column fall within an expected range.

    Args:
        df: Spark DataFrame to check.
        column: Column name to validate.
        min_val: Minimum allowed value (inclusive).
        max_val: Maximum allowed value (inclusive).

    Returns:
        QualityCheckResult indicating pass/fail.
    """
    stats = df.agg(
        F.min(column).alias("min_val"),
        F.max(column).alias("max_val"),
    ).collect()[0]

    actual_min = stats["min_val"]
    actual_max = stats["max_val"]

    passed = True
    issues = []
    if min_val is not None and actual_min is not None and actual_min < min_val:
        passed = False
        issues.append(f"min {actual_min} < {min_val}")
    if max_val is not None and actual_max is not None and actual_max > max_val:
        passed = False
        issues.append(f"max {actual_max} > {max_val}")

    message = (
        f"{column}: [{actual_min}, {actual_max}]"
        + (f" issues: {', '.join(issues)}" if issues else " OK")
    )

    return QualityCheckResult(
        check_name=f"value_range_{column}",
        passed=passed,
        message=message,
        details={"actual_min": actual_min, "actual_max": actual_max},
    )


def check_unique(df: DataFrame, columns: list[str]) -> QualityCheckResult:
    """Check that the combination of columns is unique.

    Args:
        df: Spark DataFrame to check.
        columns: Columns that should form a unique key.

    Returns:
        QualityCheckResult indicating pass/fail.
    """
    total = df.count()
    distinct = df.select(columns).distinct().count()
    duplicates = total - distinct

    return QualityCheckResult(
        check_name="uniqueness",
        passed=duplicates == 0,
        message=f"Uniqueness on {columns}: {distinct}/{total}" + (
            f" ({duplicates} duplicates)" if duplicates else ""
        ),
        details={"total": total, "distinct": distinct, "duplicates": duplicates},
    )


def run_quality_checks(
    df: DataFrame,
    table_name: str,
    layer: str,
    not_null_columns: list[str] | None = None,
    unique_columns: list[str] | None = None,
    range_checks: dict[str, tuple[float | None, float | None]] | None = None,
) -> QualityReport:
    """Run a standard suite of quality checks on a DataFrame.

    Args:
        df: Spark DataFrame to validate.
        table_name: Name of the table being checked.
        layer: Medallion layer.
        not_null_columns: Columns that must not contain nulls.
        unique_columns: Columns that should form a unique key.
        range_checks: Dict of column -> (min, max) for range validation.

    Returns:
        QualityReport with all check results.
    """
    report = QualityReport(table_name=table_name, layer=layer)
    report.row_count = df.count()

    report.results.append(check_row_count(df))

    if not_null_columns:
        report.results.append(check_no_nulls(df, not_null_columns))

    if unique_columns:
        report.results.append(check_unique(df, unique_columns))

    if range_checks:
        for col, (min_v, max_v) in range_checks.items():
            report.results.append(check_value_range(df, col, min_v, max_v))

    logger.info(report.summary)
    return report
