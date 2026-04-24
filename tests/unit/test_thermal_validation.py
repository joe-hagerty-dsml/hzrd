"""Tests for thermal support validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.thermal_support.thermal_validation import (
    ThermalValidationReport,
    ThermalValidationResult,
    run_thermal_support_validation,
    validate_nonneg,
    validate_range,
    validate_tmin_leq_tmax,
)


class TestThermalValidation:
    def test_tmin_leq_tmax_pass(self):
        df = pd.DataFrame({"temperature_min_c": [0.0, 5.0], "temperature_max_c": [10.0, 15.0]})
        result = validate_tmin_leq_tmax(df)
        assert result.passed

    def test_tmin_leq_tmax_fail(self):
        df = pd.DataFrame({"temperature_min_c": [20.0], "temperature_max_c": [10.0]})
        result = validate_tmin_leq_tmax(df)
        assert not result.passed

    def test_nonneg_pass(self):
        df = pd.DataFrame({"hdd": [0.0, 5.0, 10.0]})
        result = validate_nonneg(df, "hdd")
        assert result.passed

    def test_nonneg_fail(self):
        df = pd.DataFrame({"hdd": [-1.0, 5.0]})
        result = validate_nonneg(df, "hdd")
        assert not result.passed

    def test_range_pass(self):
        df = pd.DataFrame({"solar_thermal_loading_index": [0.1, 0.5, 0.9]})
        result = validate_range(df, "solar_thermal_loading_index", 0.0, 1.0)
        assert result.passed

    def test_run_full_validation(self):
        tables = {
            "temp": pd.DataFrame({
                "temperature_min_c": [0.0, 5.0],
                "temperature_max_c": [10.0, 15.0],
            }),
            "degree": pd.DataFrame({"hdd": [5.0, 10.0], "cdd": [0.0, 3.0]}),
            "solar": pd.DataFrame({"solar_thermal_loading_index": [0.3, 0.7]}),
        }
        reports = run_thermal_support_validation(tables)
        assert all(r.passed for r in reports)

    def test_report_summary(self):
        report = ThermalValidationReport(table_name="test", row_count=50)
        report.results.append(ThermalValidationResult("check1", True, "ok"))
        assert "PASS" in report.summary
