"""Tests for soil property validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.features.soil_support.soil_validation import (
    run_soil_property_validation,
    validate_drainage_classes,
    validate_hydrologic_groups,
    validate_no_inf,
    validate_nonneg,
    validate_range,
)


class TestSoilValidation:
    def test_valid_hsg(self):
        df = pd.DataFrame({"hydrologic_group": ["A", "B", "C", "D"]})
        result = validate_hydrologic_groups(df)
        assert result.passed

    def test_invalid_hsg(self):
        df = pd.DataFrame({"hydrologic_group": ["A", "X"]})
        result = validate_hydrologic_groups(df)
        assert not result.passed

    def test_valid_drainage(self):
        df = pd.DataFrame({"drainage_class": ["well_drained", "poorly"]})
        result = validate_drainage_classes(df)
        assert result.passed

    def test_nonneg_pass(self):
        df = pd.DataFrame({"permeability_um_s": [0.5, 10.0]})
        result = validate_nonneg(df, "permeability_um_s")
        assert result.passed

    def test_nonneg_fail(self):
        df = pd.DataFrame({"permeability_um_s": [0.5, -1.0]})
        result = validate_nonneg(df, "permeability_um_s")
        assert not result.passed

    def test_range_pass(self):
        df = pd.DataFrame({"awc_cm_cm": [0.1, 0.2]})
        result = validate_range(df, "awc_cm_cm", 0.0, 0.5)
        assert result.passed

    def test_no_inf_pass(self):
        df = pd.DataFrame({"twi": [5.0, 10.0]})
        result = validate_no_inf(df, "twi")
        assert result.passed

    def test_no_inf_fail(self):
        df = pd.DataFrame({"twi": [5.0, np.inf]})
        result = validate_no_inf(df, "twi")
        assert not result.passed

    def test_run_full_validation(self):
        tables = {
            "soil_hsg": pd.DataFrame({"hydrologic_group": ["A", "B"]}),
            "soil_drain": pd.DataFrame({"drainage_class": ["well_drained"]}),
            "soil_perm": pd.DataFrame({"permeability_um_s": [10.0]}),
            "twi_table": pd.DataFrame({"twi": [5.0, 15.0]}),
        }
        reports = run_soil_property_validation(tables)
        assert all(r.passed for r in reports)
