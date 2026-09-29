"""Guards on the drought-vs-USDM validation design.

A validation harness is the last place a silent bug is acceptable: its output is
a number someone will quote. These tests pin the decisions that make the score
mean what it claims, all of which are easy to break by accident later.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))

from hazard_platform.sources import usdm  # noqa: E402
from hazard_platform.validation import metrics as M  # noqa: E402


@pytest.fixture(scope="module")
def script():
    import validate_drought_usdm as mod

    return mod


@pytest.mark.integration
class TestNoLookAhead:
    def test_the_predictor_window_ends_at_the_assessment_date(self, script) -> None:
        """The predictors must use only weather the assessors themselves had.

        A USDM week is published Thursday for conditions through the Tuesday
        ``map_date``. Averaging the week *containing* map_date would pull in days
        after the cutoff and leak the answer, inflating every score.
        """
        dates = pd.date_range("2020-08-01", periods=40, freq="D")
        gold = pd.DataFrame({
            "date": dates,
            # a step: zero before the cutoff, huge after it
            "drought_hazard_index": [0.0] * 20 + [1000.0] * 20,
            "antecedent_precipitation_90d": [0.0] * 40,
        })
        map_date = dates[19]          # the last "before" day
        labels = pd.DataFrame({"map_date": [map_date]})
        weekly = script.to_usdm_weeks(gold, labels)
        assert len(weekly) == 1
        assert weekly.loc[0, "drought_hazard_index"] == pytest.approx(0.0), (
            "a post-cutoff value reached the predictor window"
        )
        assert weekly.loc[0, "days_in_window"] == 7

    def test_the_window_is_seven_days_not_the_calendar_week(self, script) -> None:
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        gold = pd.DataFrame({
            "date": dates,
            "drought_hazard_index": range(30),
            "antecedent_precipitation_90d": [0.0] * 30,
        })
        labels = pd.DataFrame({"map_date": [dates[14]]})
        weekly = script.to_usdm_weeks(gold, labels)
        # days 8..14 inclusive -> indices 8..14 -> mean of 8..14
        assert weekly.loc[0, "drought_hazard_index"] == pytest.approx(11.0)


@pytest.mark.integration
class TestSampleConstruction:
    def test_onset_excludes_already_dry_weeks(self) -> None:
        """Presence is dominated by persistence because the USDM is revised
        from the prior week's map; onset is the task with information in it."""
        records = []
        for i, cov in enumerate([0.0, 0.0, 90.0, 95.0, 0.0, 80.0]):
            records.append({
                "map_date": pd.Timestamp("2020-01-01") + pd.Timedelta(weeks=i),
                "fips": "44007", "county": "X", "state": "RI",
                "none": 0.0, "d0": 100.0, "d1": 100.0,
                "d2": cov, "d3": 0.0, "d4": 0.0,
            })
        labels = usdm.onset_labels(pd.DataFrame(records))
        assert list(labels["onset"]) == [False, False, True, False, False, True]
        assert not labels.loc[0, "eligible"], "no predecessor for week 1"
        assert not labels.loc[3, "eligible"], "already in drought"

    def test_the_coverage_threshold_is_applied(self) -> None:
        records = [{
            "map_date": pd.Timestamp("2020-01-01"), "fips": "44007",
            "county": "X", "state": "RI", "none": 0.0, "d0": 100.0,
            "d1": 100.0, "d2": 10.0, "d3": 0.0, "d4": 0.0,
        }]
        labels = usdm.severity_labels(pd.DataFrame(records), coverage_pct=50.0)
        assert not labels.loc[0, "in_drought"], "10 % of a county is not the county"


@pytest.mark.integration
class TestScoringIsHonest:
    def test_a_random_predictor_scores_no_skill(self, script) -> None:
        """The harness must not manufacture skill from noise."""
        import numpy as np

        rng = np.random.default_rng(11)
        n = 4000
        sample = pd.DataFrame({
            "onset": rng.uniform(size=n) < 0.02,
            "drought_hazard_index": rng.uniform(size=n),
            "year": rng.integers(2012, 2021, n),
            "state": rng.choice(list("ABCDE"), n),
            "map_date": pd.Timestamp("2015-01-01"),
        })
        table = script.score(sample)
        auc = float(table.loc[table.predictor == "drought_hazard_index", "auc_pooled"].iloc[0])
        assert 0.44 < auc < 0.56, f"noise scored AUC {auc:.3f}"

    def test_a_perfect_predictor_scores_one(self, script) -> None:
        n = 400
        onset = [True] * 40 + [False] * (n - 40)
        sample = pd.DataFrame({
            "onset": onset,
            "drought_hazard_index": [1.0] * 40 + [0.0] * (n - 40),
            "year": [2015] * n, "state": ["A"] * n,
            "map_date": pd.Timestamp("2015-01-01"),
        })
        table = script.score(sample)
        row = table[table.predictor == "drought_hazard_index"].iloc[0]
        assert row.auc_pooled == pytest.approx(1.0)
        assert row.ap_pooled == pytest.approx(1.0)

    def test_average_precision_floors_at_the_base_rate(self) -> None:
        """Why AP is quoted alongside AUC for this task: at a 1 % base rate a
        strong-looking AUC can still mean the top predictions are mostly wrong,
        and AP's no-skill value is the base rate itself."""
        y = [True] * 10 + [False] * 990
        assert M.average_precision(y, [1.0] * 1000) == pytest.approx(0.01)


@pytest.mark.integration
class TestBurnInIsExcluded:
    def test_the_score_window_starts_after_the_spin_up(self, script) -> None:
        """cwd_365d needs a year and the monthly climatology needs several, so
        scoring from the first day would score spin-up artifacts."""
        assert script.SCORE_FROM > script.START
        assert (script.SCORE_FROM - script.START).days >= 365


@pytest.mark.integration
class TestLatitudeCorrectRadiation:
    def test_extraterrestrial_radiation_falls_with_latitude(self, script) -> None:
        """The pipeline takes Ra as a per-cell constant from config, so it
        cannot vary by season. Using the latitude-correct annual mean is still
        materially better than one national constant."""
        tropical = script.fao56_annual_mean_ra(25.0)
        northern = script.fao56_annual_mean_ra(48.0)
        assert tropical > northern
        assert (tropical - northern) / tropical > 0.20, (
            "latitude should move annual-mean Ra by more than 20 % across CONUS"
        )

    def test_the_equator_is_near_the_known_value(self, script) -> None:
        """FAO-56 annual-mean Ra at the equator is about 36 MJ m-2 d-1."""
        assert 34.0 < script.fao56_annual_mean_ra(0.0) < 38.0
