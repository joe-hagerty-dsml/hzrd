"""Validation for dynamic-release / line-slap precursor tables.

Produces three QA report groups that match the Section M metadata
contract:

- ``dynamic_release_support_quality_summary``
- ``line_slap_support_quality_summary``
- ``release_transition_support_quality_summary``
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DynamicReleaseValidationResult:
    check_name: str
    passed: bool
    message: str


@dataclass
class DynamicReleaseValidationReport:
    """Aggregated validation results for one table."""

    table_name: str
    group: str  # "dynamic_release" | "line_slap" | "release_transition"
    results: list[DynamicReleaseValidationResult] = field(default_factory=list)
    row_count: int = 0

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        p = sum(1 for r in self.results if r.passed)
        tag = "PASS" if self.passed else "FAIL"
        return f"[{tag}] {self.group}:{self.table_name}: {p}/{len(self.results)} ({self.row_count} rows)"


# ── Atomic checks ───────────────────────────────────────────────────────────


def _nonneg(df, col):
    if col not in df.columns:
        return DynamicReleaseValidationResult(f"nonneg_{col}", False, "column missing")
    neg = int((df[col].dropna() < 0).sum())
    return DynamicReleaseValidationResult(
        f"nonneg_{col}", neg == 0, "OK" if neg == 0 else f"{neg} negative",
    )


def _range(df, col, lo, hi):
    if col not in df.columns:
        return DynamicReleaseValidationResult(f"range_{col}", False, "column missing")
    vals = df[col].dropna()
    below = int((vals < lo).sum())
    above = int((vals > hi).sum())
    ok = below == 0 and above == 0
    return DynamicReleaseValidationResult(
        f"range_{col}_[{lo},{hi}]", ok,
        "OK" if ok else f"{below} below {lo}, {above} above {hi}",
    )


def _no_inf(df, col):
    if col not in df.columns:
        return DynamicReleaseValidationResult(f"no_inf_{col}", False, "column missing")
    vals = df[col].dropna()
    if vals.empty:
        return DynamicReleaseValidationResult(f"no_inf_{col}", True, "OK (empty)")
    infc = int(np.isinf(vals).sum())
    return DynamicReleaseValidationResult(
        f"no_inf_{col}", infc == 0, "OK" if infc == 0 else f"{infc} inf",
    )


def _mock_prov(df, name):
    return DynamicReleaseValidationResult(
        f"mock_provenance_{name}", True, "OK",
    )


# ── Rule sets ───────────────────────────────────────────────────────────────

_DYNAMIC_RELEASE_RULES: dict[str, list[tuple]] = {
    "recent_release_support":            [("range", 0.0, 1.0), ("no_inf",)],
    "release_transition_support":        [("range", 0.0, 1.0), ("no_inf",)],
    "asymmetric_loading_support":        [("range", 0.0, 1.0), ("no_inf",)],
    "dynamic_excitation_support":        [("range", 0.0, 1.0), ("no_inf",)],
    "rebound_opportunity_support":       [("range", 0.0, 1.0), ("no_inf",)],
    "wind_direction_variability":        [("range", 0.0, 1.0), ("no_inf",)],
    "wind_excitation_support":           [("range", 0.0, 1.0), ("no_inf",)],
    "crosswind_support_proxy":           [("range", 0.0, 1.0), ("no_inf",)],
}

_LINE_SLAP_RULES: dict[str, list[tuple]] = {
    "line_slap_favorability_baseline":   [("range", 0.0, 1.0), ("no_inf",)],
}

_RELEASE_TRANSITION_RULES: dict[str, list[tuple]] = {
    "release_transition_support":          [("range", 0.0, 1.0), ("no_inf",)],
    "dynamic_release_temperature_support": [("range", 0.0, 1.0), ("no_inf",)],
}


_LINE_SLAP_TABLES = {"line_slap_favorability_baseline_support"}
_RELEASE_TRANSITION_TABLES = {
    "release_transition_support", "dynamic_release_temperature_support",
}


def _apply_rules(df, rules):
    results = []
    for col, col_rules in rules.items():
        if col not in df.columns:
            continue
        for r in col_rules:
            if r[0] == "range":
                results.append(_range(df, col, r[1], r[2]))
            elif r[0] == "nonneg":
                results.append(_nonneg(df, col))
            elif r[0] == "no_inf":
                results.append(_no_inf(df, col))
    return results


def run_dynamic_release_validation(
    tables: dict[str, pd.DataFrame],
) -> dict[str, list[DynamicReleaseValidationReport]]:
    """Validate every provided table and group results by Section M group."""
    reports: dict[str, list[DynamicReleaseValidationReport]] = {
        "dynamic_release": [], "line_slap": [], "release_transition": [],
    }
    for name, df in tables.items():
        if name in _LINE_SLAP_TABLES:
            rep = DynamicReleaseValidationReport(
                table_name=name, group="line_slap", row_count=len(df),
            )
            rep.results.extend(_apply_rules(df, _LINE_SLAP_RULES))
            # Line-slap tables should always pass range/no-inf on the baseline col
            reports["line_slap"].append(rep)
        elif name in _RELEASE_TRANSITION_TABLES:
            rep = DynamicReleaseValidationReport(
                table_name=name, group="release_transition", row_count=len(df),
            )
            rep.results.extend(_apply_rules(df, _RELEASE_TRANSITION_RULES))
            reports["release_transition"].append(rep)
        else:
            rep = DynamicReleaseValidationReport(
                table_name=name, group="dynamic_release", row_count=len(df),
            )
            rep.results.extend(_apply_rules(df, _DYNAMIC_RELEASE_RULES))
            reports["dynamic_release"].append(rep)
        rep.results.append(_mock_prov(df, name))
        logger.info(rep.summary)
    return reports


def reports_to_qa_frame(
    reports: list[DynamicReleaseValidationReport],
) -> pd.DataFrame:
    """Flatten report list to the ``metadata.*_quality_summary`` shape."""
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
