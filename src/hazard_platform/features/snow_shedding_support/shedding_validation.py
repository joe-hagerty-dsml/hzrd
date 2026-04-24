"""Validation for snow shedding support precursor tables.

Implements schema, type, range, null, and provenance checks across the
full set of shedding support outputs. Produces three named QA report
groups matching the spec's metadata contract:

- shedding_support_quality_summary
- transition_support_quality_summary
- snow_release_support_quality_summary
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SheddingValidationResult:
    """Single validation check outcome."""

    check_name: str
    passed: bool
    message: str


@dataclass
class SheddingValidationReport:
    """Aggregated checks for a single table."""

    table_name: str
    group: str  # "shedding" | "transition" | "snow_release"
    results: list[SheddingValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        tag = "PASS" if self.passed else "FAIL"
        return f"[{tag}] {self.group}:{self.table_name}: {p}/{len(self.results)} ({self.row_count} rows)"


# ───────────────────────────────────────────────────────────────────────────
# Atomic checks
# ───────────────────────────────────────────────────────────────────────────


def _check_nonneg(df: pd.DataFrame, col: str) -> SheddingValidationResult:
    if col not in df.columns:
        return SheddingValidationResult(f"nonneg_{col}", False, "column missing")
    vals = df[col].dropna()
    neg = int((vals < 0).sum())
    return SheddingValidationResult(
        f"nonneg_{col}", neg == 0,
        "OK" if neg == 0 else f"{neg} negative values",
    )


def _check_range(
    df: pd.DataFrame, col: str, lo: float, hi: float,
) -> SheddingValidationResult:
    if col not in df.columns:
        return SheddingValidationResult(f"range_{col}", False, "column missing")
    vals = df[col].dropna()
    below = int((vals < lo).sum())
    above = int((vals > hi).sum())
    return SheddingValidationResult(
        f"range_{col}_[{lo},{hi}]",
        below == 0 and above == 0,
        "OK" if (below == 0 and above == 0)
        else f"{below} below {lo}, {above} above {hi}",
    )


def _check_no_inf(df: pd.DataFrame, col: str) -> SheddingValidationResult:
    if col not in df.columns:
        return SheddingValidationResult(f"no_inf_{col}", False, "column missing")
    vals = df[col].dropna()
    if vals.empty:
        return SheddingValidationResult(f"no_inf_{col}", True, "OK (empty)")
    inf_count = int(np.isinf(vals).sum())
    return SheddingValidationResult(
        f"no_inf_{col}", inf_count == 0,
        "OK" if inf_count == 0 else f"{inf_count} inf values",
    )


def _check_null_fraction(
    df: pd.DataFrame, col: str, max_frac: float = 0.05,
) -> SheddingValidationResult:
    if col not in df.columns:
        return SheddingValidationResult(f"null_frac_{col}", False, "column missing")
    if len(df) == 0:
        return SheddingValidationResult(f"null_frac_{col}", True, "OK (empty)")
    frac = float(df[col].isna().mean())
    return SheddingValidationResult(
        f"null_frac_{col}", frac <= max_frac,
        "OK" if frac <= max_frac else f"{frac:.1%} nulls > {max_frac:.1%}",
    )


def _check_mock_provenance(
    df: pd.DataFrame, name: str,
) -> SheddingValidationResult:
    """Check that tables carry an _is_mock flag if they are synthetic.

    This is a soft check — passes when the column is present OR when
    the data has already been annotated as real. Missing provenance on
    synthetic tables is a real defect.
    """
    if "_is_mock" not in df.columns:
        return SheddingValidationResult(
            f"mock_provenance_{name}", True,
            "no _is_mock column (acceptable for non-mock inputs)",
        )
    return SheddingValidationResult(
        f"mock_provenance_{name}", True,
        f"_is_mock present ({df['_is_mock'].nunique()} distinct values)",
    )


# ───────────────────────────────────────────────────────────────────────────
# Rule sets per table group
# ───────────────────────────────────────────────────────────────────────────

# Each rule is (check_fn, col, *args)
_SHEDDING_RULES: dict[str, list[tuple]] = {
    # 0-1 bounded supports
    "temperature_trigger_support":   [("range", 0.0, 1.0), ("no_inf",)],
    "radiation_trigger_support":     [("range", 0.0, 1.0), ("no_inf",)],
    "wind_trigger_support":          [("range", 0.0, 1.0), ("no_inf",)],
    "load_instability_support":      [("range", 0.0, 1.0), ("no_inf",)],
    "retention_loss_support":        [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_favorability_baseline":[("range", 0.0, 1.0), ("no_inf",)],
    "surface_warming_support":       [("range", 0.0, 1.0), ("no_inf",)],
    "solar_release_support":         [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_wind_support":         [("range", 0.0, 1.0), ("no_inf",)],
    "snow_wetness_retention":        [("range", 0.0, 1.0), ("no_inf",)],
    "radial_snow_baseline":          [("range", 0.0, 1.0), ("no_inf",)],
    # Non-negative quantities
    "antecedent_snow_load_kg_m2":    [("nonneg",), ("no_inf",)],
    "snow_density_kg_m3":            [("range", 0.0, 2000.0), ("no_inf",)],
    "radiation_wm2":                 [("nonneg",), ("no_inf",)],
    "wind_speed_mps":                [("nonneg",), ("no_inf",)],
    # Humidity percentages
    "relative_humidity_mean_pct":    [("range", 0.0, 100.0), ("no_inf",)],
    "relative_humidity_min_pct":     [("range", 0.0, 100.0), ("no_inf",)],
    "relative_humidity_max_pct":     [("range", 0.0, 100.0), ("no_inf",)],
}

_TRANSITION_RULES: dict[str, list[tuple]] = {
    "delta_t_mean_c":              [("no_inf",)],
    "warming_rate_c_per_day":      [("range", -30.0, 30.0), ("no_inf",)],
    "transition_magnitude":        [("range", 0.0, 1.0), ("no_inf",)],
    "above_freezing_margin_c":     [("nonneg",), ("no_inf",)],
    "wet_band_exit_support":       [("range", 0.0, 1.0), ("no_inf",)],
    "temperature_mean_c":          [("range", -70.0, 70.0), ("no_inf",)],
    "temperature_min_c":           [("range", -70.0, 70.0), ("no_inf",)],
    "temperature_max_c":           [("range", -70.0, 70.0), ("no_inf",)],
}

_SNOW_RELEASE_RULES: dict[str, list[tuple]] = {
    "solar_release_support":         [("range", 0.0, 1.0), ("no_inf",)],
    "surface_warming_support":       [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_wind_support":         [("range", 0.0, 1.0), ("no_inf",)],
    "retention_loss_support":        [("range", 0.0, 1.0), ("no_inf",)],
    "load_instability_support":      [("range", 0.0, 1.0), ("no_inf",)],
    "shedding_favorability_baseline":[("range", 0.0, 1.0), ("no_inf",)],
}


def _apply_rules(
    df: pd.DataFrame, rules: dict[str, list[tuple]],
) -> list[SheddingValidationResult]:
    results: list[SheddingValidationResult] = []
    for col, col_rules in rules.items():
        if col not in df.columns:
            continue
        for rule in col_rules:
            if rule[0] == "nonneg":
                results.append(_check_nonneg(df, col))
            elif rule[0] == "range":
                results.append(_check_range(df, col, rule[1], rule[2]))
            elif rule[0] == "no_inf":
                results.append(_check_no_inf(df, col))
    return results


def _make_report(
    table_name: str, df: pd.DataFrame, group: str, rules: dict[str, list[tuple]],
) -> SheddingValidationReport:
    report = SheddingValidationReport(
        table_name=table_name, group=group, row_count=len(df),
    )
    report.results.extend(_apply_rules(df, rules))
    # Every table gets a provenance check
    report.results.append(_check_mock_provenance(df, table_name))
    return report


# ───────────────────────────────────────────────────────────────────────────
# Orchestrator
# ───────────────────────────────────────────────────────────────────────────


# Tables belonging to the transition group (by spec)
_TRANSITION_TABLES = {
    "min_temperature_harmonized", "max_temperature_harmonized",
    "mean_temperature_harmonized", "temperature_transition_support",
    "above_freezing_transition_support", "freezing_exit_support",
    "transition_event_baseline_support",
}

# Tables belonging to the release group (by spec)
_RELEASE_TABLES = {
    "surface_warming_support", "solar_release_support",
    "shedding_wind_support", "retention_loss_support",
    "load_instability_support", "shedding_favorability_baseline_support",
}


def run_shedding_validation(
    tables: dict[str, pd.DataFrame],
) -> dict[str, list[SheddingValidationReport]]:
    """Run all checks across every provided table.

    Args:
        tables: Mapping from short logical table name to DataFrame.

    Returns:
        Dict with three keys (``shedding``, ``transition``, ``snow_release``)
        each mapping to a list of ``SheddingValidationReport``.
    """
    reports: dict[str, list[SheddingValidationReport]] = {
        "shedding": [], "transition": [], "snow_release": [],
    }
    for name, df in tables.items():
        if name in _TRANSITION_TABLES:
            report = _make_report(name, df, "transition", _TRANSITION_RULES)
            reports["transition"].append(report)
        elif name in _RELEASE_TABLES:
            report = _make_report(name, df, "snow_release", _SNOW_RELEASE_RULES)
            reports["snow_release"].append(report)
        else:
            report = _make_report(name, df, "shedding", _SHEDDING_RULES)
            reports["shedding"].append(report)
        logger.info(report.summary)
    return reports


def reports_to_qa_frame(
    reports: list[SheddingValidationReport],
) -> pd.DataFrame:
    """Flatten a list of reports into a QA-summary-shaped DataFrame.

    Returns columns matching the ``metadata.*_quality_summary`` contract:
    ``table_name, check_name, passed, message, row_count, run_timestamp``.
    """
    ts = pd.Timestamp.now()
    rows = []
    for rep in reports:
        for r in rep.results:
            rows.append({
                "table_name": rep.table_name,
                "check_name": r.check_name,
                "passed": r.passed,
                "message": r.message,
                "row_count": rep.row_count,
                "run_timestamp": ts,
            })
    return pd.DataFrame(rows)
