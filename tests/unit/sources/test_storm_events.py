"""Tests for the NOAA Storm Events reader.

The load-bearing concern is the county-versus-zone coding. ``CZ_FIPS`` holds a
county FIPS when ``CZ_TYPE`` is 'C' and an NWS forecast-zone number when it is
'Z', and EVERY ice-storm event is zone-coded - all 327 of them in 2015. Treating
that column as a county FIPS does not fail loudly: it joins ice storms onto
whichever counties happen to share those numbers, and the result looks like
plausible data.
"""

from __future__ import annotations

import gzip
import io
import json

import pandas as pd
import pytest

from hazard_platform.sources import storm_events as SE

COUNTIES = pd.DataFrame([
    {"fips": "45059", "state": "SC", "name": "Laurens County"},
    {"fips": "45087", "state": "SC", "name": "Union County"},
    {"fips": "48415", "state": "TX", "name": "Scurry County"},
    {"fips": "01033", "state": "AL", "name": "Colbert County"},
])


def _detail(**over) -> pd.DataFrame:
    base = {
        "EVENT_TYPE": "Ice Storm", "STATE": "SOUTH CAROLINA", "STATE_FIPS": 45,
        "CZ_TYPE": "Z", "CZ_FIPS": 12, "CZ_NAME": "LAURENS",
        "BEGIN_YEARMONTH": 201502, "BEGIN_DAY": 16,
    }
    base.update(over)
    return pd.DataFrame([base])


@pytest.mark.unit
class TestZoneCodingTrap:
    def test_a_zone_coded_event_joins_by_NAME_not_by_cz_fips(self) -> None:
        """CZ_FIPS 12 is NWS zone 12, not county 45012.

        The correct answer is Laurens County, 45059. Anything that returns
        45012 has read a zone number as a county FIPS.
        """
        got, report = SE.county_day_events(_detail(), ("Ice Storm",), COUNTIES)
        assert list(got["fips"]) == ["45059"]
        assert report["zone_coded_fraction"] == pytest.approx(1.0)

    def test_the_zone_name_match_rate_is_reported(self) -> None:
        """A partial join must be visible. About 14 % of zone names are
        descriptive regions with no county of that name, and silently dropping
        them makes absence of a label look like absence of a storm.
        """
        detail = pd.concat([
            _detail(),
            _detail(CZ_NAME="COASTAL PENDER", STATE="NORTH CAROLINA", STATE_FIPS=37),
        ], ignore_index=True)
        _got, report = SE.county_day_events(detail, ("Ice Storm",), COUNTIES)
        assert report["name_match_fraction"] == pytest.approx(0.5)
        assert report["unmatched_places"] == pytest.approx(1.0)

    def test_an_unmatched_zone_is_dropped_not_guessed(self) -> None:
        got, _report = SE.county_day_events(
            _detail(CZ_NAME="CENTRAL COLUMBIA RIVER GORGE"), ("Ice Storm",), COUNTIES,
        )
        assert got.empty

    def test_county_coded_events_also_resolve_by_name(self) -> None:
        """County-coded rows carry the county name too, so one path serves both
        and there is no branch to get wrong."""
        got, _r = SE.county_day_events(
            _detail(CZ_TYPE="C", CZ_FIPS=59, CZ_NAME="LAURENS"),
            ("Ice Storm",), COUNTIES,
        )
        assert list(got["fips"]) == ["45059"]


@pytest.mark.unit
class TestNameNormalisation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("Laurens County", "LAURENS"), ("LAURENS", "LAURENS"),
         ("St. Martin Parish", "ST. MARTIN"), ("Nome Census Area", "NOME"),
         ("Juneau City and Borough", "JUNEAU"), ("  union  ", "UNION")],
    )
    def test_census_suffixes_are_stripped(self, raw, expected) -> None:
        assert SE.normalise_place(raw) == expected

    def test_missing_names_do_not_become_the_string_nan(self) -> None:
        assert SE.normalise_place(None) == ""
        assert SE.normalise_place(float("nan")) == ""


@pytest.mark.unit
class TestFiltering:
    def test_only_the_requested_event_types_are_kept(self) -> None:
        detail = pd.concat([
            _detail(),
            _detail(EVENT_TYPE="Winter Storm"),
            _detail(EVENT_TYPE="Hail"),
        ], ignore_index=True)
        got, report = SE.county_day_events(detail, ("Ice Storm",), COUNTIES)
        assert report["events"] == pytest.approx(1.0)
        assert set(got["event_type"]) == {"Ice Storm"}

    def test_no_matching_events_returns_an_empty_frame_not_an_error(self) -> None:
        got, report = SE.county_day_events(_detail(), ("Tornado",), COUNTIES)
        assert got.empty
        assert report["events"] == pytest.approx(0.0)

    def test_duplicate_zone_rows_for_one_county_day_collapse(self) -> None:
        """Several zones can cover one county on one day; the label is "an ice
        storm was recorded", so it must not count twice."""
        detail = pd.concat([_detail(), _detail()], ignore_index=True)
        got, _r = SE.county_day_events(detail, ("Ice Storm",), COUNTIES)
        assert len(got) == 1

    def test_the_date_is_built_from_yearmonth_and_day(self) -> None:
        got, _r = SE.county_day_events(
            _detail(BEGIN_YEARMONTH=201512, BEGIN_DAY=3), ("Ice Storm",), COUNTIES,
        )
        assert got.loc[0, "date"] == pd.Timestamp("2015-12-03")


@pytest.mark.unit
class TestFetch:
    def test_the_cache_is_read_without_touching_the_network(self, tmp_path) -> None:
        frame = _detail()
        buffer = io.BytesIO()
        with gzip.open(buffer, "wt") as handle:
            frame.to_csv(handle, index=False)
        cache = tmp_path / "storm_events_2015.csv.gz"
        cache.write_bytes(buffer.getvalue())
        got = SE.fetch_year(2015, cache_dir=tmp_path, index_url="http://127.0.0.1:9/x")
        assert len(got) == 1
        assert got.loc[0, "EVENT_TYPE"] == "Ice Storm"

    def test_the_newest_revision_is_chosen(self) -> None:
        """Filenames carry a processing date that changes when NCEI
        reprocesses, so the name cannot be constructed - and if two revisions
        are listed the later one is the current data."""
        index = json.dumps([
            "StormEvents_details-ftp_v1.0_d2015_c20210101.csv.gz",
            "StormEvents_details-ftp_v1.0_d2015_c20260323.csv.gz",
        ])
        assert SE._detail_filename(2015, index).endswith("c20260323.csv.gz")

    def test_a_missing_year_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="no Storm Events detail file"):
            SE._detail_filename(1812, "nothing here")
