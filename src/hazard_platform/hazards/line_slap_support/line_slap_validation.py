"""Output validation for the Line Slap Support Model (Section 18)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class LineSlapValidationResult:
    check_name: str
    passed: bool
    message: str


@dataclass
class LineSlapValidationReport:
    """Aggregated validation results for one model output."""

    table_name: str
    results: list[LineSlapValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        tag = "PASS" if self.passed else "FAIL"
        return f"[{tag}] {self.table_name}: {p}/{len(self.results)} ({self.row_count} rows)"


# Rule map: column → list of (kind, *args)
_GOLD_RULES: dict[str, list[tuple]] = {
    "recent_release_support":      [("range", 0.0, 1.0), ("no_inf",)],
    "release_transition_support":  [("range", 0.0, 1.0), ("no_inf",)],
    "asymmetric_loading_support":  [("range", 0.0, 1.0), ("no_inf",)],
    "dynamic_excitation_support":  [("range", 0.0, 1.0), ("no_inf",)],
    "rebound_opportunity_support": [("range", 0.0, 1.0), ("no_inf",)],
    "line_slap_baseline":          [("range", 0.0, 1.0), ("no_inf",)],
    "line_slap_probability":       [("range", 0.0, 1.0), ("no_inf",)],
    "line_slap_intensity":         [("range", 0.0, 1.0), ("no_inf",)],
    "line_slap_support_index":     [("range", 0.0, 1.0), ("no_inf",), ("not_null",)],
    "line_slap_percentile":        [("range", 0.0, 100.0), ("no_inf",)],
    "antecedent_ice_state":        [("nonneg",), ("no_inf",)],
    "antecedent_snow_state":       [("nonneg",), ("no_inf",)],
    "cumulative_line_slap_opportunity_3d":  [("nonneg",), ("no_inf",)],
    "cumulative_line_slap_opportunity_7d":  [("nonneg",), ("no_inf",)],
    "cumulative_line_slap_opportunity_30d": [("nonneg",), ("no_inf",)],
    "chronic_line_slap_functional":         [("nonneg",), ("no_inf",)],
    "line_slap_exceedance_count_7d":        [("nonneg",), ("no_inf",)],
}

_REQUIRED_COLUMNS = {
    "h3_index_res9", "grid_cell_id", "date", "timestamp",
    "antecedent_ice_state", "antecedent_snow_state",
    "recent_release_support", "release_transition_support",
    "asymmetric_loading_support", "dynamic_excitation_support",
    "rebound_opportunity_support",
    "line_slap_baseline", "line_slap_probability", "line_slap_intensity",
    "cumulative_line_slap_opportunity_3d",
    "cumulative_line_slap_opportunity_7d",
    "cumulative_line_slap_opportunity_30d",
    "chronic_line_slap_functional", "line_slap_exceedance_count_7d",
    "line_slap_anomaly", "line_slap_percentile",
    "line_slap_support_index",
    "source_forcing", "model_version", "run_id", "processing_timestamp",
}


# ── Atomic checks ───────────────────────────────────────────────────────────


def _check_range(df, col, lo, hi) -> LineSlapValidationResult:
    if col not in df.columns:
        return LineSlapValidationResult(f"range_{col}", False, "column missing")
    vals = df[col].dropna()
    below = int((vals < lo).sum())
    above = int((vals > hi).sum())
    ok = below == 0 and above == 0
    return LineSlapValidationResult(
        f"range_{col}_[{lo},{hi}]", ok,
        "OK" if ok else f"{below} below {lo}, {above} above {hi}",
    )


def _check_nonneg(df, col) -> LineSlapValidationResult:
    if col not in df.columns:
        return LineSlapValidationResult(f"nonneg_{col}", False, "column missing")
    neg = int((df[col].dropna() < 0).sum())
    return LineSlapValidationResult(
        f"nonneg_{col}", neg == 0,
        "OK" if neg == 0 else f"{neg} negative values",
    )


def _check_no_inf(df, col) -> LineSlapValidationResult:
    if col not in df.columns:
        return LineSlapValidationResult(f"no_inf_{col}", False, "column missing")
    vals = df[col].dropna()
    if vals.empty:
        return LineSlapValidationResult(f"no_inf_{col}", True, "OK (empty)")
    infc = int(np.isinf(vals).sum())
    return LineSlapValidationResult(
        f"no_inf_{col}", infc == 0,
        "OK" if infc == 0 else f"{infc} inf values",
    )


def _check_not_null(df, col) -> LineSlapValidationResult:
    if col not in df.columns:
        return LineSlapValidationResult(f"not_null_{col}", False, "column missing")
    n_null = int(df[col].isna().sum())
    return LineSlapValidationResult(
        f"not_null_{col}", n_null == 0,
        "OK" if n_null == 0 else f"{n_null} nulls",
    )


def _check_schema_columns(df) -> LineSlapValidationResult:
    missing = _REQUIRED_COLUMNS - set(df.columns)
    return LineSlapValidationResult(
        "schema_columns", not missing,
        "OK" if not missing else f"missing: {sorted(missing)}",
    )


def validate_line_slap_model_output(
    output: pd.DataFrame,
    table_name: str = "gold.grid_daily_line_slap_support",
) -> LineSlapValidationReport:
    """Run the full validation battery against the pipeline output."""
    report = LineSlapValidationReport(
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


def report_to_qa_frame(report: LineSlapValidationReport) -> pd.DataFrame:
    """Flatten to the QA summary shape."""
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
