"""Tests for the US Drought Monitor reader.

The load-bearing assumption is that the category percentages are CUMULATIVE -
``d2`` means "D2 or worse". If the service ever returns exclusive bands instead,
every severity threshold downstream quietly becomes a different question and the
numbers still look plausible, so that invariant is asserted on every fetch.
"""

from __future__ import annotations

import datetime
import json

import pandas as pd
import pytest

from hazard_platform.sources import usdm


def _rows(**over) -> list[dict]:
    base = {
        "mapDate": "2020-09-01T00:00:00", "fips": "44007",
        "county": "Providence County", "state": "RI",
        "none": 0.0, "d0": 100.0, "d1": 100.0, "d2": 100.0, "d3": 0.0, "d4": 0.0,
        "validStart": "2020-09-01T00:00:00", "validEnd": "2020-09-07T23:59:59",
    }
    base.update(over)
    return [base]


def _frame(records: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    for column in ("none", *usdm.CATEGORIES):
        frame[column] = pd.to_numeric(frame[column])
    return frame


@pytest.mark.unit
class TestCumulativeGuard:
    def test_a_cumulative_response_passes(self) -> None:
        usdm.assert_cumulative(_frame(_rows()))

    def test_exclusive_bands_are_refused(self) -> None:
        """The defect this guard exists for.

        Exclusive bands can sum to 100 across all categories while violating
        d0 >= d1 >= d2, and read as a much drier county than reality.
        """
        bad = _frame(_rows(none=10.0, d0=20.0, d1=30.0, d2=40.0, d3=0.0, d4=0.0))
        with pytest.raises(RuntimeError, match="not cumulative"):
            usdm.assert_cumulative(bad)

    def test_percentages_must_cover_the_county(self) -> None:
        with pytest.raises(RuntimeError, match="do not cover the county"):
            usdm.assert_cumulative(_frame(_rows(none=50.0, d0=20.0, d1=0.0,
                                                d2=0.0, d3=0.0, d4=0.0)))

    def test_rounding_residue_is_tolerated(self) -> None:
        usdm.assert_cumulative(_frame(_rows(none=0.02, d0=99.99, d1=99.99,
                                            d2=0.0, d3=0.0, d4=0.0)))

    def test_an_empty_frame_is_not_an_error(self) -> None:
        usdm.assert_cumulative(pd.DataFrame())


@pytest.mark.unit
class TestFetch:
    def test_the_cache_is_read_without_touching_the_network(self, tmp_path) -> None:
        cache = tmp_path / "usdm.json"
        cache.write_text(json.dumps(_rows()))
        got = usdm.fetch_state(
            "RI", datetime.date(2020, 9, 1), datetime.date(2020, 9, 8),
            cache_path=cache, url="http://127.0.0.1:9/never",
        )
        assert len(got) == 1
        assert got.loc[0, "fips"] == "44007"
        assert got.loc[0, "d2"] == pytest.approx(100.0)

    def test_fips_keeps_its_leading_zero(self, tmp_path) -> None:
        """A FIPS is a string. Read as an integer, Alabama's 01001 becomes
        1001, which is nothing, and the county join silently drops."""
        cache = tmp_path / "usdm.json"
        cache.write_text(json.dumps(_rows(fips="01001")))
        got = usdm.fetch_state(
            "AL", datetime.date(2020, 9, 1), datetime.date(2020, 9, 8),
            cache_path=cache, url="http://127.0.0.1:9/never",
        )
        assert got.loc[0, "fips"] == "01001"

    def test_an_empty_response_is_refused_by_default(self, tmp_path) -> None:
        """The service answers a bad area-of-interest with [] and HTTP 200, so
        an empty list is as likely a malformed request as a real gap - a numeric
        state FIPS returns exactly this."""
        cache = tmp_path / "usdm.json"
        cache.write_text(json.dumps([]))
        with pytest.raises(RuntimeError, match="no rows"):
            usdm.fetch_state(
                "44", datetime.date(2020, 9, 1), datetime.date(2020, 9, 8),
                cache_path=cache,
            )

    def test_an_empty_response_can_be_allowed_explicitly(self, tmp_path) -> None:
        cache = tmp_path / "usdm.json"
        cache.write_text(json.dumps([]))
        got = usdm.fetch_state(
            "RI", datetime.date(2020, 9, 1), datetime.date(2020, 9, 8),
            cache_path=cache, allow_empty=True,
        )
        assert got.empty

    def test_the_api_date_format_is_not_iso(self) -> None:
        """The service wants M/D/YYYY; an ISO date returns nothing."""
        assert usdm._as_api_date(datetime.date(2020, 9, 1)) == "9/1/2020"
        assert usdm._as_api_date(datetime.date(2020, 12, 31)) == "12/31/2020"


@pytest.mark.unit
class TestLabels:
    def _series(self, coverages: list[float]) -> pd.DataFrame:
        records = []
        for i, cov in enumerate(coverages):
            records.append({
                "mapDate": f"2020-0{(i // 4) + 1}-{(i % 4) * 7 + 1:02d}T00:00:00",
                "fips": "44007", "county": "Providence County", "state": "RI",
                "none": 0.0, "d0": 100.0, "d1": 100.0, "d2": cov, "d3": 0.0, "d4": 0.0,
                "validStart": "2020-01-01T00:00:00", "validEnd": "2020-01-07T00:00:00",
            })
        frame = _frame(records)
        frame["map_date"] = pd.to_datetime(frame["mapDate"])
        return frame

    def test_severity_uses_the_coverage_threshold(self) -> None:
        """5 % of a county in D2 is not a county in D2."""
        got = usdm.severity_labels(self._series([5.0, 60.0]), coverage_pct=50.0)
        assert list(got["in_drought"]) == [False, True]

    def test_onset_excludes_weeks_that_were_already_in_drought(self) -> None:
        """The reason onset is the task worth scoring: presence is dominated by
        persistence, because the USDM is revised from the prior week's map."""
        got = usdm.onset_labels(self._series([0.0, 80.0, 90.0, 95.0]))
        assert list(got["onset"]) == [False, True, False, False]

    def test_the_first_week_has_no_predecessor_and_is_excluded(self) -> None:
        got = usdm.onset_labels(self._series([90.0, 95.0]))
        assert not got.loc[0, "eligible"], "week 1 cannot be an onset"

    def test_re_entry_after_recovery_counts_again(self) -> None:
        got = usdm.onset_labels(self._series([80.0, 0.0, 85.0]))
        assert list(got["onset"]) == [False, False, True]

    def test_an_unknown_level_is_refused(self) -> None:
        with pytest.raises(ValueError, match="level must be one of"):
            usdm.severity_labels(self._series([50.0]), level="d9")


@pytest.mark.unit
class TestIsolatedArchiveErrorsVersusChangedEncoding:
    """A single bad record and a changed encoding are different failures.

    One tolerance cannot tell them apart, and treating them the same is wrong
    either way: crash on 1 bad row in 36,800 and no validation ever runs; repair
    a wholesale switch to exclusive bands and every severity threshold silently
    changes meaning. The real case that prompted this is Baca County, Colorado
    for 2018-06-05, which publishes d2 = 100.00 against d1 = 99.49.
    """

    def _many(self, n: int, **over) -> pd.DataFrame:
        base = {"none": 0.0, "d0": 100.0, "d1": 100.0, "d2": 100.0,
                "d3": 0.0, "d4": 0.0}
        base.update(over)
        return _frame([dict(base) for _ in range(n)])

    def test_one_small_breach_is_flagged_as_isolated(self) -> None:
        frame = self._many(500)
        frame.loc[0, "d1"] = 99.49
        frame.loc[0, "none"] = 0.51
        with pytest.raises(usdm._IsolatedInconsistency):
            usdm.assert_cumulative(frame)

    def test_a_widespread_breach_is_a_changed_encoding(self) -> None:
        frame = self._many(500, none=10.0, d0=90.0, d1=30.0, d2=40.0)
        with pytest.raises(RuntimeError, match="too widespread") as caught:
            usdm.assert_cumulative(frame)
        assert not isinstance(caught.value, usdm._IsolatedInconsistency), (
            "a changed encoding must not be repairable"
        )

    def test_a_single_LARGE_breach_is_still_only_a_bad_record(self) -> None:
        """Magnitude was the first discriminator tried, and it was wrong.

        The real archive contains Cimarron County, Oklahoma for 2018-06-05:
        d2 = 100.00 against d0 = 37.37, off by 62.6 points. That is wildly
        wrong and still 1 row in 44,275 - a corrupt record, not a re-encoded
        feed. Only prevalence distinguishes the two.
        """
        frame = self._many(500)
        frame.loc[0, ["d0", "d1", "none"]] = [37.37, 37.37, 62.63]
        with pytest.raises(usdm._IsolatedInconsistency):
            usdm.assert_cumulative(frame)
        repaired, fixed = usdm.repair_cumulative(frame)
        assert fixed >= 1
        usdm.assert_cumulative(repaired)

    def test_repair_enforces_the_cumulative_ordering(self) -> None:
        frame = self._many(3)
        frame.loc[0, "d1"] = 99.49
        frame.loc[0, "none"] = 0.51
        repaired, fixed = usdm.repair_cumulative(frame)
        assert fixed >= 1
        assert repaired.loc[0, "d1"] == pytest.approx(100.0)
        usdm.assert_cumulative(repaired)

    def test_repair_keeps_none_consistent_with_d0(self) -> None:
        """The bug the first repair had.

        Raising d0 without lowering `none` trades a cumulative violation for a
        coverage violation, and the second assert then fails.
        """
        frame = self._many(2)
        frame.loc[0, ["d0", "d1", "d2", "none"]] = [99.49, 99.49, 100.0, 0.51]
        repaired, _fixed = usdm.repair_cumulative(frame)
        total = repaired.loc[0, "none"] + repaired.loc[0, "d0"]
        assert total == pytest.approx(100.0)
        usdm.assert_cumulative(repaired)

    def test_a_clean_frame_is_left_alone(self) -> None:
        frame = self._many(10)
        repaired, fixed = usdm.repair_cumulative(frame)
        assert fixed == 0
        pd.testing.assert_frame_equal(repaired, frame)
