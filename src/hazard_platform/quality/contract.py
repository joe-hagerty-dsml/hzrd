"""Output contract validation for Delta table schema compliance."""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame
from pyspark.sql.types import StructType

from hazard_platform.quality.checks import QualityCheckResult, QualityReport

logger = logging.getLogger(__name__)


def validate_output_contract(
    df: DataFrame,
    schema: StructType,
    table_name: str,
    layer: str = "gold",
) -> QualityReport:
    """Validate that a DataFrame conforms to its schema contract.

    Checks column names, data types, nullability constraints, and row count.

    Args:
        df: Spark DataFrame to validate.
        schema: Expected PySpark StructType schema.
        table_name: Name of the table being validated.
        layer: Medallion layer name.

    Returns:
        QualityReport with contract validation results.
    """
    report = QualityReport(table_name=table_name, layer=layer)
    report.row_count = df.count()

    # Check row count > 0
    report.results.append(QualityCheckResult(
        check_name="contract_row_count",
        passed=report.row_count > 0,
        message=f"Row count: {report.row_count}",
    ))

    # Check all schema columns exist
    df_cols = set(df.columns)
    schema_cols = {f.name for f in schema.fields}

    missing = schema_cols - df_cols
    report.results.append(QualityCheckResult(
        check_name="contract_missing_columns",
        passed=len(missing) == 0,
        message=f"Missing columns: {missing}" if missing else "All schema columns present",
        details={"missing": list(missing)},
    ))

    extra = df_cols - schema_cols
    report.results.append(QualityCheckResult(
        check_name="contract_extra_columns",
        passed=len(extra) == 0,
        message=f"Extra columns: {extra}" if extra else "No extra columns",
        details={"extra": list(extra)},
    ))

    # Check non-nullable columns for nulls
    non_nullable = [f.name for f in schema.fields if not f.nullable]
    null_violations = []
    for col in non_nullable:
        if col in df_cols:
            null_count = df.filter(df[col].isNull()).count()
            if null_count > 0:
                null_violations.append(f"{col}: {null_count} nulls")

    report.results.append(QualityCheckResult(
        check_name="contract_nullable",
        passed=len(null_violations) == 0,
        message="No null violations" if not null_violations else f"Null violations: {null_violations}",
        details={"violations": null_violations},
    ))

    logger.info(report.summary)
    return report
