"""Output validation for the Snow Shedding Support Model.

Runs schema / type / range / null checks against the gold-layer output and
produces a QA frame matching the ``gold.shedding_support_quality_summary``
contract registered by the 5E precursor framework.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SheddingModelValidationResult:
    check_name: str
    passed: bool
    message: str


@dataclass
class SheddingModelValidationReport:
    """Aggregated validation results for one model output."""

    table_name: str
    results: list[SheddingModelValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        tag = "PASS" if self.passed else "FAIL"
        return f"[{tag}] {self.table_name}: {p}/{len(self.results)} ({self.row_count} rows)"


# Rule map: column → list of (kind, *args). "kind" ∈ {range, nonneg, no_inf, not_null}
_GOLD_RULES: dict[str, list[tuple]] = {
    "temperature_trigger":  [("range", 0.0, 1.0), ("no_inf",)],
    "radiation_trigger":    [("range", 0.0, 1.0), ("no_inf",)],
    "wind_trigger":         [("range", 0.0, 1.0), ("no_inf",)],
    "load_instability":     [("range", 0.0, 1.0), ("no_inf",)],
    "retention_loss":       [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_baseline":    [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_probability": [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_intensity":   [("range", 0.0, 1.0), ("no_inf",)],
    "snow_shedding_support_index": [("range", 0.0, 1.0), ("no_inf",), ("not_null",)],
    "shedding_percentile":  [("range", 0.0, 100.0), ("no_inf",)],
    "antecedent_snow_load": [("nonneg",), ("no_inf",)],
    "cumulative_shedding_opportunity_3d":  [("nonneg",), ("no_inf",)],
    "cumulative_shedding_opportunity_7d":  [("nonneg",), ("no_inf",)],
    "cumulative_shedding_opportunity_30d": [("nonneg",), ("no_inf",)],
    "chronic_shedding_functional":         [("nonneg",), ("no_inf",)],
    "shedding_exceedance_count_7d":        [("nonneg",), ("no_inf",)],
}

_REQUIRED_COLUMNS = {
    "h3_index_res9", "grid_cell_id", "date", "timestamp",
    "antecedent_radial_snow", "antecedent_snow_load",
    "temperature_trigger", "radiation_trigger", "wind_trigger",
    "load_instability", "retention_loss",
    "shedding_baseline", "shedding_probability", "shedding_intensity",
    "cumulative_shedding_opportunity_3d",
    "cumulative_shedding_opportunity_7d",
    "cumulative_shedding_opportunity_30d",
    "chronic_shedding_functional", "shedding_exceedance_count_7d",
    "shedding_anomaly", "shedding_percentile",
    "snow_shedding_support_index",
    "source_forcing", "model_version", "run_id", "processing_timestamp",
}


# ── Atomic checks ───────────────────────────────────────────────────────────


def _check_range(df: pd.DataFrame, col: str, lo: float, hi: float) -> SheddingModelValidationResult:
    if col not in df.columns:
        return SheddingModelValidationResult(f"range_{col}", False, "column missing")
    vals = df[col].dropna()
    below = int((vals < lo).sum())
    above = int((vals > hi).sum())
    ok = below == 0 and above == 0
    return SheddingModelValidationResult(
        f"range_{col}_[{lo},{hi}]", ok,
        "OK" if ok else f"{below} below {lo}, {above} above {hi}",
    )


def _check_nonneg(df: pd.DataFrame, col: str) -> SheddingModelValidationResult:
    if col not in df.columns:
        return SheddingModelValidationResult(f"nonneg_{col}", False, "column missing")
    neg = int((df[col].dropna() < 0).sum())
    return SheddingModelValidationResult(
        f"nonneg_{col}", neg == 0,
        "OK" if neg == 0 else f"{neg} negative values",
    )


def _check_no_inf(df: pd.DataFrame, col: str) -> SheddingModelValidationResult:
    if col not in df.columns:
        return SheddingModelValidationResult(f"no_inf_{col}", False, "column missing")
    vals = df[col].dropna()
    if vals.empty:
        return SheddingModelValidationResult(f"no_inf_{col}", True, "OK (empty)")
    infc = int(np.isinf(vals).sum())
    return SheddingModelValidationResult(
        f"no_inf_{col}", infc == 0,
        "OK" if infc == 0 else f"{infc} inf values",
    )


def _check_not_null(df: pd.DataFrame, col: str) -> SheddingModelValidationResult:
    if col not in df.columns:
        return SheddingModelValidationResult(f"not_null_{col}", False, "column missing")
    n_null = int(df[col].isna().sum())
    return SheddingModelValidationResult(
        f"not_null_{col}", n_null == 0,
        "OK" if n_null == 0 else f"{n_null} null values",
    )


def _check_schema_columns(df: pd.DataFrame) -> SheddingModelValidationResult:
    missing = _REQUIRED_COLUMNS - set(df.columns)
    return SheddingModelValidationResult(
        "schema_columns", not missing,
        "OK" if not missing else f"missing: {sorted(missing)}",
    )


# ── Orchestrator ────────────────────────────────────────────────────────────


def validate_shedding_model_output(
    output: pd.DataFrame,
    table_name: str = "gold.grid_daily_snow_shedding_support",
) -> SheddingModelValidationReport:
    """Run the full validation battery against a model-output frame."""
    report = SheddingModelValidationReport(
        table_name=table_name, row_count=len(output),
    )
    report.results.append(_check_schema_columns(output))

    for col, rules in _GOLD_RULES.items():
        if col not in output.columns:
            continue
        for rule in rules:
            if rule[0] == "range":
                report.results.append(_check_range(output, col, rule[1], rule[2]))
            elif rule[0] == "nonneg":
                report.results.append(_check_nonneg(output, col))
            elif rule[0] == "no_inf":
                report.results.append(_check_no_inf(output, col))
            elif rule[0] == "not_null":
                report.results.append(_check_not_null(output, col))
    logger.info(report.summary)
    return report


def report_to_qa_frame(report: SheddingModelValidationReport) -> pd.DataFrame:
    """Flatten to the ``metadata.shedding_support_quality_summary`` shape."""
    ts = pd.Timestamp.now()
    return pd.DataFrame([
        {
            "table_name": report.table_name,
            "check_name": r.check_name,
            "passed": r.passed,
            "message": r.message,
            "row_count": report.row_count,
            "run_timestamp": ts,
        }
        for r in report.results
    ])
