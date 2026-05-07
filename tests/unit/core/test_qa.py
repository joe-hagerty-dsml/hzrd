"""Unit tests for core/qa.py."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest

from hazard_platform.core import qa


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_index_res9": ["a", "b", "c"],
            "value": [1.0, 2.0, np.nan],
            "canonical_crs": ["EPSG:4326", "EPSG:4326", "EPSG:3857"],
            "mode": ["historical", "short_term", "weird"],
            "run_id": ["r"] * 3,
            "model_version": ["1"] * 3,
            "config_version": ["1"] * 3,
            "processing_timestamp": [pd.Timestamp("2026-01-01")] * 3,
            "quality_flag": ["ok"] * 3,
            "source_forcing": ["mock"] * 3,
        }
    )


@pytest.mark.unit
class TestCheckRequiredColumns:
    def test_pass(self, df) -> None:
        r = qa.check_required_columns(df, ["h3_index_res9", "value"])
        assert r.passed
        assert r.fail_count == 0

    def test_fail(self, df) -> None:
        r = qa.check_required_columns(df, ["h3_index_res9", "missing_col"])
        assert not r.passed
        assert r.fail_examples == ["missing_col"]


@pytest.mark.unit
class TestCheckNoDuplicateKeys:
    def test_pass(self, df) -> None:
        r = qa.check_no_duplicate_keys(df, ["h3_index_res9"])
        assert r.passed

    def test_fail(self) -> None:
        df2 = pd.DataFrame({"k": ["a", "a", "b"]})
        r = qa.check_no_duplicate_keys(df2, ["k"])
        assert not r.passed
        assert r.fail_count == 2


@pytest.mark.unit
class TestCheckValueRange:
    def test_pass(self, df) -> None:
        r = qa.check_value_range(df, "value", lo=0.0, hi=10.0)
        assert r.passed

    def test_fail_below(self, df) -> None:
        df = df.assign(value=[-1.0, 2.0, 3.0])
        r = qa.check_value_range(df, "value", lo=0.0, hi=10.0)
        assert not r.passed
        assert r.fail_count == 1


@pytest.mark.unit
class TestCheckNullFraction:
    def test_within_tolerance(self, df) -> None:
        r = qa.check_null_fraction(df, "value", max_null_fraction=0.5)
        assert r.passed

    def test_exceeds_tolerance(self, df) -> None:
        r = qa.check_null_fraction(df, "value", max_null_fraction=0.1)
        assert not r.passed


@pytest.mark.unit
class TestCheckCanonicalCRS:
    def test_fail(self, df) -> None:
        r = qa.check_canonical_crs(df)
        assert not r.passed
        assert r.fail_count == 1
        assert "EPSG:3857" in r.fail_examples


@pytest.mark.unit
class TestCheckModeInSet:
    def test_fail(self, df) -> None:
        r = qa.check_mode_in_set(
            df, valid_modes={"historical", "short_term", "medium_term"},
        )
        assert not r.passed
        assert "weird" in r.fail_examples


@pytest.mark.unit
class TestProvenanceEnvelope:
    def test_pass(self, df) -> None:
        r = qa.check_provenance_envelope(df)
        assert r.passed

    def test_fail_when_missing(self, df) -> None:
        r = qa.check_provenance_envelope(df.drop(columns=["run_id"]))
        assert not r.passed


@pytest.mark.unit
class TestRunQASuite:
    def test_collects_results_and_status(self, df) -> None:
        suite = qa.run_qa_suite(
            df,
            [
                qa.check_provenance_envelope,
                partial(qa.check_value_range, column="value", lo=0.0, hi=10.0),
                partial(qa.check_canonical_crs,),
            ],
            table_name="test.table",
        )
        assert suite.table_name == "test.table"
        assert suite.n_rows == 3
        names = [r.name for r in suite.results]
        assert "provenance_envelope" in names
        # canonical_crs check fails
        assert "canonical_crs" in suite.failed_check_names

    def test_to_frame(self, df) -> None:
        suite = qa.run_qa_suite(
            df, [qa.check_provenance_envelope], table_name="t",
        )
        out = suite.to_frame()
        assert list(out.columns) == [
            "table", "check", "passed", "severity", "fail_count", "message",
        ]
