"""Tests for corrosion support validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.corrosion_support.corrosion_validation import (
    CorrosionValidationReport,
    run_corrosion_support_validation,
    validate_domain,
    validate_no_inf,
    validate_nonneg,
    validate_null_fraction,
    validate_range,
)


class TestCorrosionValidation:
    def test_nonneg_pass(self):
        df = pd.DataFrame({"chloride_dry_mg_m2_day": [0.5, 10.0, 30.0]})
        result = validate_nonneg(df, "chloride_dry_mg_m2_day")
        assert result.passed

    def test_nonneg_fail(self):
        df = pd.DataFrame({"chloride_dry_mg_m2_day": [0.5, -1.0]})
        result = validate_nonneg(df, "chloride_dry_mg_m2_day")
        assert not result.passed

    def test_range_pass(self):
        df = pd.DataFrame({"tow_fraction": [0.1, 0.5, 0.9]})
        result = validate_range(df, "tow_fraction", 0.0, 1.0)
        assert result.passed

    def test_range_fail(self):
        df = pd.DataFrame({"tow_fraction": [0.1, 1.5]})
        result = validate_range(df, "tow_fraction", 0.0, 1.0)
        assert not result.passed

    def test_no_inf_pass(self):
        df = pd.DataFrame({"chloride_loading_index": [5.0, 10.0]})
        result = validate_no_inf(df, "chloride_loading_index")
        assert result.passed

    def test_no_inf_fail(self):
        df = pd.DataFrame({"chloride_loading_index": [5.0, np.inf]})
        result = validate_no_inf(df, "chloride_loading_index")
        assert not result.passed

    def test_null_fraction_pass(self):
        df = pd.DataFrame({"precipitation_mm": [1.0, 2.0, 3.0, None]})
        result = validate_null_fraction(df, "precipitation_mm", max_fraction=0.5)
        assert result.passed

    def test_domain_pass(self):
        df = pd.DataFrame({"corrosivity_category": ["C1", "C2", "C3"]})
        result = validate_domain(df, "corrosivity_category", {"C1", "C2", "C3", "C4", "C5", "CX"})
        assert result.passed

    def test_domain_fail(self):
        df = pd.DataFrame({"corrosivity_category": ["C1", "INVALID"]})
        result = validate_domain(df, "corrosivity_category", {"C1", "C2", "C3", "C4", "C5", "CX"})
        assert not result.passed

    def test_missing_column(self):
        df = pd.DataFrame({"other_col": [1.0]})
        result = validate_nonneg(df, "missing_col")
        assert not result.passed

    def test_run_full_validation(self):
        tables = {
            "deposition": pd.DataFrame({
                "chloride_dry_mg_m2_day": [1.0, 5.0],
                "sulfur_dry_mg_m2_day": [0.5, 2.0],
            }),
            "wetness": pd.DataFrame({
                "tow_fraction": [0.3, 0.7],
                "wet_dry_cycle_count_30d": [5, 10],
            }),
            "baseline": pd.DataFrame({
                "corrosion_baseline_index": [0.2, 0.6],
                "corrosivity_category": ["C2", "C4"],
            }),
        }
        reports = run_corrosion_support_validation(tables)
        assert all(r.passed for r in reports)

    def test_report_summary(self):
        report = CorrosionValidationReport(table_name="test", row_count=100)
        from hazard_platform.features.corrosion_support.corrosion_validation import CorrosionValidationResult
        report.results.append(CorrosionValidationResult("check1", True, "ok"))
        assert "PASS" in report.summary
        assert "100 rows" in report.summary
