"""Tests for the ASOS hourly surface-wind reader.

Two failures here are silent and both have been observed from the live
service: a large request comes back TRUNCATED mid-stream, and a blank gust
column reads as calm air if it is filled with zero rather than with the
sustained wind.
"""

from __future__ import annotations

import urllib.error

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources import asos

#: Two stations, a few reports, exactly as the service formats them: a
#: header, blank gusts where none was notable, and an irregular cadence
#: because SPECIALs are interleaved with routine hourly reports.
CSV = (
    "station,valid,sknt,gust,drct\n"
    "PVD,2020-08-04 00:51,10.00,,180.00\n"
    "PVD,2020-08-04 03:12,28.00,41.00,170.00\n"
    "PVD,2020-08-04 03:51,25.00,38.00,190.00\n"
    "PVD,2020-08-05 00:51,6.00,,0.00\n"
    "BID,2020-08-04 00:56,14.00,,200.00\n"
    "BID,2020-08-04 02:30,30.00,45.00,210.00\n"
)

#: With the archive coverage fields the live service actually returns.
GEOJSON_WITH_DATES = (
    '{"type":"FeatureCollection","features":['
    '{"type":"Feature","id":"PVD","geometry":{"type":"Point",'
    '"coordinates":[-71.4325,41.7219]},"properties":{"elevation":19.0,'
    '"archive_begin":"1973-01-01","archive_end":null,"online":true}}]}'
)

GEOJSON = (
    '{"type":"FeatureCollection","features":['
    '{"type":"Feature","id":"PVD","geometry":{"type":"Point",'
    '"coordinates":[-71.4325,41.7219]},"properties":{"elevation":19.0}},'
    '{"type":"Feature","id":"BID","geometry":{"type":"Point",'
    '"coordinates":[-71.58,41.17]},"properties":{"elevation":33.0}}]}'
)


def _cached(tmp_path):
    """Seed the cache so no request is made.

    The name comes from :func:`asos.cache_name` rather than being spelled
    out here. A hard-coded name is not merely brittle - when it stops
    matching, the reader MISSES the cache and queries the live service, so
    the test goes green against real data while reporting on its fixture.
    These tests did exactly that once, when the report types and field list
    joined the key.
    """
    start, end = pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06")
    (tmp_path / asos.cache_name(["PVD", "BID"], start, end)).write_text(CSV)
    return start, end


@pytest.mark.unit
class TestTheFixtureIsActuallyUsed:
    """The cache must HIT, because a miss silently becomes a live request."""

    def test_the_seeded_name_is_the_name_the_reader_looks_for(
        self, tmp_path,
    ) -> None:
        start, end = _cached(tmp_path)
        seeded = {f.name for f in tmp_path.iterdir()}
        assert asos.cache_name(["PVD", "BID"], start, end) in seeded

    def test_reading_with_an_unreachable_service_still_succeeds(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Proof the fixture is served from cache and not from the network."""
        start, end = _cached(tmp_path)

        def explode(*args, **kwargs):
            raise AssertionError("the reader went to the network")

        monkeypatch.setattr(asos, "_get", explode)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        assert len(obs) == 6

    def test_a_cached_body_without_the_requested_fields_is_refused(
        self, tmp_path, monkeypatch,
    ) -> None:
        """A pre-``drct`` body must raise by name, not fail obscurely."""
        start, end = pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06")
        stale = "station,valid,sknt,gust\nPVD,2020-08-04 00:51,10.00,\n"
        (tmp_path / asos.cache_name(["PVD"], start, end)).write_text(stale)
        monkeypatch.setattr(
            asos, "_get", lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("should not request"),
            ),
        )
        with pytest.raises(RuntimeError, match="missing requested field"):
            asos.fetch_observations(["PVD"], start, end, cache_dir=tmp_path)


@pytest.mark.unit
class TestTheCacheKeyDistinguishesRequests:
    """Different requests must not share a cache entry."""

    def test_report_types_change_the_key(self) -> None:
        start, end = pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06")
        routine = asos.cache_name(["PVD"], start, end, report_types=(3,))
        both = asos.cache_name(["PVD"], start, end, report_types=(3, 4))
        # Half the rows and 0.05 AUC apart; sharing a file would serve one
        # as the other.
        assert routine != both

    def test_the_field_list_changes_the_key(self) -> None:
        start, end = pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06")
        assert asos.cache_name(
            ["PVD"], start, end, fields=("sknt", "gust"),
        ) != asos.cache_name(["PVD"], start, end)


@pytest.mark.unit
class TestUnits:
    def test_knots_become_metres_per_second(self, tmp_path) -> None:
        start, end = _cached(tmp_path)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        # 10 kt is 5.144 m/s. Inverting the factor gives 19.4, which is also
        # a plausible-looking wind speed.
        assert obs["wind_mps"].iloc[0] == pytest.approx(5.1444, abs=1e-3)

    def test_the_knot_factor_is_exact(self) -> None:
        assert asos.KNOTS_TO_MPS == pytest.approx(0.5144444, abs=1e-6)


@pytest.mark.unit
class TestTheMissingGustIsNotCalm:
    """ASOS reports a gust only when one is notable. A blank means nothing
    gusty happened, so the sustained wind is the honest fill; zero would say
    the air was still at the moment the wind was blowing 10 kt."""

    def test_a_blank_gust_falls_back_to_the_sustained_wind(
        self, tmp_path,
    ) -> None:
        start, end = _cached(tmp_path)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        blank = obs[obs["timestamp"] == pd.Timestamp("2020-08-04 00:51")]
        assert blank["gust_mps"].iloc[0] == pytest.approx(
            blank["wind_mps"].iloc[0],
        )

    def test_a_blank_gust_is_never_zero(self, tmp_path) -> None:
        start, end = _cached(tmp_path)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        assert (obs["gust_mps"] > 0).all()

    def test_a_reported_gust_exceeds_its_sustained_wind(self, tmp_path) -> None:
        start, end = _cached(tmp_path)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        assert (obs["gust_mps"] >= obs["wind_mps"] - 1e-9).all()


@pytest.mark.unit
class TestTruncationIsAnErrorNotPartialData:
    """The service truncates a large chunked response mid-stream.

    Returning what arrived would hand back a partial archive that is
    indistinguishable from a quiet period - and quiet periods are what
    this data is used to rule out.

    The fixtures here raise ``IncompleteRead`` UNWRAPPED, which is how the
    service actually fails. That matters: the original handler was
    ``except (URLError, OSError)``, and ``IncompleteRead`` subclasses
    neither, so it never caught a single truncation. The test that was
    supposed to prove otherwise raised ``OSError(IncompleteRead(...))`` -
    a fixture shaped to the handler rather than to the service - and
    passed while the real failure propagated raw out of the reader.
    """

    def test_IncompleteRead_is_not_an_OSError(self) -> None:
        """The premise, pinned so the handler cannot regress to OSError."""
        from http.client import IncompleteRead

        assert not issubclass(IncompleteRead, OSError)
        assert not issubclass(IncompleteRead, urllib.error.URLError)
        assert issubclass(IncompleteRead, asos.TRUNCATION_ERRORS)

    def test_a_persistently_truncating_service_raises(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Never a partial frame, however far the request is split."""
        from http.client import IncompleteRead

        def truncate(url, *, timeout_s):
            raise IncompleteRead(b"half a file")

        monkeypatch.setattr(asos, "_get", truncate)
        with pytest.raises(RuntimeError, match="truncat"):
            asos.fetch_observations(
                ["PVD"], pd.Timestamp("2017-01-01"),
                pd.Timestamp("2017-01-20"), cache_dir=tmp_path,
            )

    def test_the_split_is_bounded(self, tmp_path, monkeypatch) -> None:
        """A doomed request must not fan out without limit."""
        from http.client import IncompleteRead

        calls = []

        def truncate(url, *, timeout_s):
            calls.append(url)
            raise IncompleteRead(b"")

        monkeypatch.setattr(asos, "_get", truncate)
        with pytest.raises(RuntimeError):
            asos.fetch_observations(
                ["PVD", "BID"], pd.Timestamp("2010-01-01"),
                pd.Timestamp("2020-01-01"), cache_dir=tmp_path,
            )
        assert len(calls) < 2 ** 12, f"{len(calls)} requests for one failure"

    def test_a_truncation_is_SPLIT_and_retried(
        self, tmp_path, monkeypatch,
    ) -> None:
        """A request too large to serve must still return complete data.

        The stub truncates any request covering more than ten days and
        serves anything shorter, which is the service's observed behaviour:
        the limit is a generation deadline, not a fixed size.
        """
        from http.client import IncompleteRead

        served = []

        def by_size(url, *, timeout_s):
            import re

            y1, m1, d1, y2, m2, d2 = (
                int(re.search(f"{k}=([0-9]+)", url).group(1))
                for k in ("year1", "month1", "day1", "year2", "month2", "day2")
            )
            first = pd.Timestamp(year=y1, month=m1, day=d1)
            last = pd.Timestamp(year=y2, month=m2, day=d2)
            if (last - first).days > 10:
                raise IncompleteRead(b"too much")
            served.append((first, last))
            rows = ["station,valid,sknt,gust,drct"]
            for day in pd.date_range(first, last, freq="D"):
                rows.append(f"PVD,{day:%Y-%m-%d} 00:51,10.00,,180.00")
            return "\n".join(rows) + "\n"

        monkeypatch.setattr(asos, "_get", by_size)
        obs = asos.fetch_observations(
            ["PVD"], pd.Timestamp("2017-01-01"), pd.Timestamp("2017-02-01"),
            cache_dir=tmp_path,
        )
        assert len(served) > 1, "the request was never split"
        # Every day in the window is present exactly once: complete, and
        # not double-counted at the split boundaries.
        days = pd.to_datetime(obs["timestamp"]).dt.normalize()
        expected = pd.date_range("2017-01-01", "2017-02-01", freq="D")
        assert sorted(days.unique()) == list(expected)
        assert days.duplicated().sum() == 0

    def test_a_split_window_does_not_double_count_its_overlap_day(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Both halves of a split include the midpoint day in full.

        Left alone, that day carries twice the reports, which the resampler
        reads as a genuine doubling of observation density rather than as
        an artefact of how the request was issued.
        """
        from http.client import IncompleteRead

        def by_size(url, *, timeout_s):
            import re

            d1 = int(re.search("day1=([0-9]+)", url).group(1))
            d2 = int(re.search("day2=([0-9]+)", url).group(1))
            if d2 - d1 > 4:
                raise IncompleteRead(b"too much")
            rows = ["station,valid,sknt,gust,drct"]
            for day in range(d1, d2 + 1):
                rows.append(f"PVD,2017-01-{day:02d} 00:51,10.00,,180.00")
            return "\n".join(rows) + "\n"

        monkeypatch.setattr(asos, "_get", by_size)
        obs = asos.fetch_observations(
            ["PVD"], pd.Timestamp("2017-01-01"), pd.Timestamp("2017-01-11"),
            cache_dir=tmp_path,
        )
        assert len(obs) == len(obs.drop_duplicates(subset=["station",
                                                           "timestamp"]))

    def test_a_non_size_failure_fails_FAST(self, tmp_path, monkeypatch) -> None:
        """A typo'd station must not fan out into hundreds of requests."""
        calls = []

        def refused(url, *, timeout_s):
            calls.append(url)
            raise urllib.error.URLError("connection refused")

        monkeypatch.setattr(asos, "_get", refused)
        with pytest.raises(RuntimeError, match="not a response-size"):
            asos.fetch_observations(
                ["NOPE"], pd.Timestamp("2010-01-01"),
                pd.Timestamp("2020-01-01"), cache_dir=tmp_path,
            )
        assert len(calls) == 1

    def test_an_empty_response_is_an_error_not_an_empty_frame(
        self, tmp_path, monkeypatch,
    ) -> None:
        monkeypatch.setattr(
            asos, "_get", lambda url, *, timeout_s: "station,valid,sknt,gust\n",
        )
        with pytest.raises(RuntimeError, match="no observations"):
            asos.fetch_observations(
                ["PVD"], pd.Timestamp("2020-08-03"),
                pd.Timestamp("2020-08-06"), cache_dir=tmp_path,
            )

    def test_no_stations_is_rejected_up_front(self) -> None:
        with pytest.raises(ValueError, match="no stations"):
            asos.fetch_observations(
                [], pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02"),
            )


@pytest.mark.unit
class TestReportTypes:
    def test_specials_are_requested_by_default(self) -> None:
        """A SPECIAL is issued when conditions change abruptly, which is the
        convective gust a routine-only feed misses. Measured on Oklahoma and
        Kansas 2017, including them lifts Thunderstorm Wind from 0.7009 to
        0.7542 and roughly doubles the row count."""
        assert asos.SPECIAL in asos.DEFAULT_REPORT_TYPES
        assert asos.ROUTINE in asos.DEFAULT_REPORT_TYPES


@pytest.mark.unit
class TestDailySummary:
    def _daily(self, tmp_path):
        start, end = _cached(tmp_path)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        return asos.daily_wind(obs)

    def test_the_peak_gust_is_the_daily_maximum(self, tmp_path) -> None:
        daily = self._daily(tmp_path)
        pvd = daily[(daily["station"] == "PVD")
                    & (daily["date"] == pd.Timestamp("2020-08-04"))]
        assert pvd["peak_gust_mps"].iloc[0] == pytest.approx(
            41.0 * asos.KNOTS_TO_MPS,
        )

    def test_days_are_separated(self, tmp_path) -> None:
        daily = self._daily(tmp_path)
        pvd = daily[daily["station"] == "PVD"].set_index("date")
        assert len(pvd) == 2
        assert (
            pvd.loc[pd.Timestamp("2020-08-04"), "peak_gust_mps"]
            > pvd.loc[pd.Timestamp("2020-08-05"), "peak_gust_mps"]
        )

    def test_the_threshold_count_is_reports_not_hours(self, tmp_path) -> None:
        """ASOS cadence is irregular once SPECIALs are in, so converting a
        count to a duration would assume a spacing the feed does not have."""
        daily = self._daily(tmp_path)
        assert "observations_above" in daily.columns
        assert daily["observations_above"].dtype.kind == "i"

    def test_a_calm_day_counts_zero_rather_than_going_missing(
        self, tmp_path,
    ) -> None:
        daily = self._daily(tmp_path)
        calm = daily[daily["date"] == pd.Timestamp("2020-08-05")]
        assert (calm["observations_above"] == 0).all()

    def test_an_empty_frame_raises(self) -> None:
        with pytest.raises(ValueError, match="no observations"):
            asos.daily_wind(pd.DataFrame(columns=["station", "timestamp"]))


@pytest.mark.unit
class TestStationMatching:
    @staticmethod
    def _stations():
        return pd.DataFrame({
            "station": ["PVD", "BID"],
            "latitude": [41.7219, 41.17],
            "longitude": [-71.4325, -71.58],
        })

    def test_the_nearest_station_wins(self) -> None:
        got = asos.nearest_station(
            np.array([41.82]), np.array([-71.41]), self._stations(),
        )
        assert got["station"].iloc[0] == "PVD"
        assert got["station_km"].iloc[0] < 20.0

    def test_the_distance_is_returned_not_just_the_id(self) -> None:
        """The distance is the number that decides whether an observation is
        usable: a median 19 km is fine for a synoptic field and hopeless for
        a one-to-five kilometre downburst, which is why hourly wind improves
        convective DETECTION and not convective MAGNITUDE."""
        got = asos.nearest_station(
            np.array([41.17]), np.array([-71.58]), self._stations(),
        )
        assert got["station_km"].iloc[0] == pytest.approx(0.0, abs=0.5)

    def test_metadata_parses_position_and_elevation(self, tmp_path) -> None:
        (tmp_path / "RI_ASOS.geojson").write_text(GEOJSON)
        frame = asos.fetch_station_metadata(("RI_ASOS",), cache_dir=tmp_path)
        pvd = frame[frame["station"] == "PVD"].iloc[0]
        assert pvd["latitude"] == pytest.approx(41.7219)
        assert pvd["longitude"] == pytest.approx(-71.4325)
        assert pvd["elevation_m"] == pytest.approx(19.0)

    def test_a_longitude_sign_is_not_dropped(self, tmp_path) -> None:
        """GeoJSON is (lon, lat) and swapping them puts Rhode Island in
        Somalia, at a finite distance from everything."""
        (tmp_path / "RI_ASOS.geojson").write_text(GEOJSON)
        frame = asos.fetch_station_metadata(("RI_ASOS",), cache_dir=tmp_path)
        assert (frame["longitude"] < 0).all()
        assert (frame["latitude"] > 0).all()


@pytest.mark.unit
class TestTheVectorMeanDirection:
    """A scalar mean of compass bearings is wrong at the wrap."""

    def test_directions_either_side_of_north_average_to_north(self) -> None:
        """350 and 10 are ten degrees apart. Their scalar mean is 180.

        That is the failure this guards: 180 is not an error value, it is a
        perfectly ordinary southerly, pointing the exact opposite way to
        both inputs.
        """
        degrees = pd.Series([350.0, 10.0])
        speeds = pd.Series([8.0, 8.0])
        mean = asos._vector_mean_direction(degrees, speeds)
        assert mean == pytest.approx(0.0, abs=1e-6) or mean == pytest.approx(
            360.0, abs=1e-6,
        )
        assert abs(mean - 180.0) > 90.0

    def test_a_consistent_direction_is_returned_unchanged(self) -> None:
        mean = asos._vector_mean_direction(
            pd.Series([200.0, 205.0, 195.0]), pd.Series([5.0, 6.0, 7.0]),
        )
        assert mean == pytest.approx(200.0, abs=0.2)

    def test_calm_reports_do_not_drag_the_mean_north(self) -> None:
        """ASOS encodes calm and variable as ``drct=0``, which is due north.

        Averaging those in would pull every light-wind hour toward north.
        """
        with_calm = asos._vector_mean_direction(
            pd.Series([270.0, 0.0, 0.0, 270.0]),
            pd.Series([10.0, 0.0, 0.0, 12.0]),
        )
        assert with_calm == pytest.approx(270.0, abs=1e-6)

    def test_exactly_opposed_reports_have_no_mean_direction(self) -> None:
        """Rather than 0.0, which would read as due north."""
        assert np.isnan(asos._vector_mean_direction(
            pd.Series([90.0, 270.0]), pd.Series([5.0, 5.0]),
        ))

    def test_all_calm_has_no_mean_direction(self) -> None:
        assert np.isnan(asos._vector_mean_direction(
            pd.Series([0.0, 0.0]), pd.Series([0.0, 0.0]),
        ))


@pytest.mark.unit
class TestResamplingToARegularAxis:
    """Irregular reports -> the fixed step the panel builder needs."""

    def _observations(self, tmp_path):
        start, end = _cached(tmp_path)
        return asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )

    def test_the_axis_is_evenly_spaced(self, tmp_path) -> None:
        regular = asos.resample_regular(
            self._observations(tmp_path), freq="1h",
        )
        for _, group in regular.groupby("station"):
            spacing = group["timestamp"].diff().dropna().unique()
            assert len(spacing) == 1
            assert spacing[0] == pd.Timedelta("1h")

    def test_every_station_shares_one_axis(self, tmp_path) -> None:
        """Panels group cells by an identical date axis; ragged stations
        would split into separate panels and shorten each one's windows."""
        regular = asos.resample_regular(
            self._observations(tmp_path), freq="1h",
        )
        axes = {
            tuple(group["timestamp"])
            for _, group in regular.groupby("station")
        }
        assert len(axes) == 1

    def test_a_bin_takes_the_PEAK_not_the_mean(self, tmp_path) -> None:
        """The 03:12 SPECIAL gusting 41 kt and the 03:51 routine at 38 kt
        share an hour. The maximum is the point of reading SPECIALs."""
        regular = asos.resample_regular(
            self._observations(tmp_path), freq="1h",
        )
        hour = regular[
            (regular["station"] == "PVD")
            & (regular["timestamp"] == pd.Timestamp("2020-08-04 03:00"))
        ].iloc[0]
        assert hour["reports"] == 2
        assert hour["gust_mps"] == pytest.approx(41.0 * asos.KNOTS_TO_MPS, abs=1e-3)
        assert hour["wind_mps"] == pytest.approx(28.0 * asos.KNOTS_TO_MPS, abs=1e-3)

    def test_an_hour_with_no_report_is_NaN_not_zero(self, tmp_path) -> None:
        """Filling a gap with zero invents calm; dropping it leaves a
        ragged axis that silently shortens every window."""
        regular = asos.resample_regular(
            self._observations(tmp_path), freq="1h",
        )
        gaps = regular[regular["reports"] == 0]
        assert len(gaps) > 0
        assert gaps["wind_mps"].isna().all()
        assert gaps["gust_mps"].isna().all()

    def test_the_axis_can_be_pinned_to_a_requested_window(self, tmp_path) -> None:
        regular = asos.resample_regular(
            self._observations(tmp_path), freq="1h",
            start=pd.Timestamp("2020-08-04"), end=pd.Timestamp("2020-08-04 23:00"),
        )
        assert regular["timestamp"].min() == pd.Timestamp("2020-08-04 00:00")
        assert regular["timestamp"].max() == pd.Timestamp("2020-08-04 23:00")

    def test_a_daily_frequency_is_the_same_function(self, tmp_path) -> None:
        daily = asos.resample_regular(self._observations(tmp_path), freq="D")
        pvd = daily[
            (daily["station"] == "PVD")
            & (daily["timestamp"] == pd.Timestamp("2020-08-04"))
        ].iloc[0]
        assert pvd["gust_mps"] == pytest.approx(41.0 * asos.KNOTS_TO_MPS, abs=1e-3)

    def test_resampling_nothing_raises(self) -> None:
        with pytest.raises(ValueError, match="no observations"):
            asos.resample_regular(pd.DataFrame())


@pytest.mark.unit
class TestTheWindPanel:
    """The frame the wind hazard pipeline actually runs on."""

    def _inputs(self, tmp_path):
        start, end = _cached(tmp_path)
        obs = asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )
        stations = pd.DataFrame({
            "station": ["PVD", "BID"],
            "latitude": [41.7219, 41.17],
            "longitude": [-71.4325, -71.58],
        })
        grid = pd.DataFrame({
            "h3_index_res9": ["cell_north", "cell_south"],
            "centroid_lat": [41.73, 41.18],
            "centroid_lon": [-71.43, -71.57],
        })
        return obs, grid, stations

    def test_it_carries_the_columns_the_pipeline_reads(self, tmp_path) -> None:
        obs, grid, stations = self._inputs(tmp_path)
        panel = asos.wind_panel(obs, grid, stations, freq="1h")
        assert {
            "h3_index_res9", "timestamp", "wind_speed_mps",
            "wind_direction_deg", "gust_speed_mps",
        } <= set(panel.columns)

    def test_each_cell_takes_its_nearest_station(self, tmp_path) -> None:
        obs, grid, stations = self._inputs(tmp_path)
        panel = asos.wind_panel(obs, grid, stations, freq="1h")
        assignment = panel.groupby("h3_index_res9")["station"].unique()
        assert assignment["cell_north"].tolist() == ["PVD"]
        assert assignment["cell_south"].tolist() == ["BID"]

    def test_the_station_distance_stays_in_the_frame(self, tmp_path) -> None:
        """Not a detail: the cell is assigned a point observation from a
        median 19 km away, and that is the model's spatial limit."""
        obs, grid, stations = self._inputs(tmp_path)
        panel = asos.wind_panel(obs, grid, stations, freq="1h")
        assert panel["station_km"].notna().all()
        assert panel["station_km"].max() < 5.0

    def test_cells_beyond_a_distance_can_be_dropped(self, tmp_path) -> None:
        obs, grid, stations = self._inputs(tmp_path)
        far = pd.concat([grid, pd.DataFrame({
            "h3_index_res9": ["cell_far"],
            "centroid_lat": [44.0], "centroid_lon": [-68.0],
        })], ignore_index=True)
        panel = asos.wind_panel(
            obs, far, stations, freq="1h", max_station_km=50.0,
        )
        assert "cell_far" not in set(panel["h3_index_res9"])

    def test_dropping_every_cell_raises(self, tmp_path) -> None:
        obs, grid, stations = self._inputs(tmp_path)
        # Both cells sit under a kilometre from their station, so the
        # threshold has to be tighter than that to exclude every one.
        with pytest.raises(RuntimeError, match="no cell has a station"):
            asos.wind_panel(obs, grid, stations, max_station_km=0.05)

    def test_a_cell_assigned_an_UNOBSERVED_station_raises(self, tmp_path) -> None:
        """Merging it would produce an all-NaN series, which is
        indistinguishable from a genuinely quiet period."""
        obs, grid, stations = self._inputs(tmp_path)
        stations = pd.concat([stations, pd.DataFrame({
            "station": ["XXX"], "latitude": [41.735], "longitude": [-71.425],
        })], ignore_index=True)
        with pytest.raises(RuntimeError, match="no observations"):
            asos.wind_panel(obs, grid, stations, freq="1h")

    def test_a_grid_without_centroids_raises(self, tmp_path) -> None:
        obs, _, stations = self._inputs(tmp_path)
        with pytest.raises(ValueError, match="grid needs"):
            asos.wind_panel(obs, pd.DataFrame({"h3_index_res9": ["c"]}), stations)

    def test_the_panel_runs_through_the_wind_pipeline(self, tmp_path) -> None:
        """The end of the wiring: observations in, hazard index out, with
        the cadence declared and therefore checked."""
        from hazard_platform.hazards.wind.config import WindHazardModelConfig
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

        obs, grid, stations = self._inputs(tmp_path)
        panel = asos.wind_panel(
            obs, grid, stations, freq="1h",
            start=pd.Timestamp("2020-08-04"),
            end=pd.Timestamp("2020-08-05 23:00"),
        )
        support = grid.assign(
            h3_res7="p7", h3_res8="p8", grid_cell_id=["c0", "c1"],
            z0_m=0.1, slope_deg=4.0, distance_to_coast_km=2.0,
            marine_exposure=0.8, gust_factor=1.5,
        )
        config = WindHazardModelConfig()
        config.cadence.samples_per_day = 24.0
        config.gust.measured_column = "gust_speed_mps"
        result = WindHazardPipeline(config).run(panel, support)
        assert len(result) == 2 * 48
        assert result["hazard_index"].notna().any()
        # The MEASURED gust is what drove it, so the reported factor is the
        # observed ratio rather than the support frame's assumed 1.5.
        observed = result["gust_factor"].dropna()
        assert not np.allclose(observed, 1.5)


@pytest.mark.unit
class TestTheVectorizedResampleMatchesTheLoop:
    """The grouped reduction must equal the per-group loop it replaced.

    The loop was replaced for speed - at validation scale it is ~790,000
    iterations and dominates the run - and speed is not a reason to change
    an answer. The reference below is the original implementation, kept
    here rather than in the module so the two cannot drift together.
    """

    @staticmethod
    def _by_loop(observations: pd.DataFrame, freq: str) -> pd.DataFrame:
        frame = observations.copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame["bin"] = frame["timestamp"].dt.floor(freq)
        rows = []
        for (station, bin_start), group in frame.groupby(["station", "bin"]):
            rows.append({
                "station": station,
                "timestamp": bin_start,
                "wind_mps": group["wind_mps"].max(),
                "gust_mps": group["gust_mps"].max(),
                "direction_deg": asos._vector_mean_direction(
                    group["direction_deg"], group["wind_mps"],
                ),
                "reports": len(group),
            })
        return pd.DataFrame(rows)

    def _observations(self, tmp_path):
        start, end = _cached(tmp_path)
        return asos.fetch_observations(
            ["PVD", "BID"], start, end, cache_dir=tmp_path,
        )

    @pytest.mark.parametrize("freq", ["1h", "3h", "D"])
    def test_every_bin_agrees_with_the_loop(self, tmp_path, freq) -> None:
        observations = self._observations(tmp_path)
        reference = self._by_loop(observations, freq)
        # The vectorized path reindexes onto a complete axis; the loop only
        # produced bins that had reports, so compare on those.
        actual = asos.resample_regular(observations, freq=freq)
        merged = reference.merge(
            actual, on=["station", "timestamp"], suffixes=("_ref", "_new"),
        )
        assert len(merged) == len(reference)
        for column in ("wind_mps", "gust_mps", "reports"):
            np.testing.assert_array_equal(
                merged[f"{column}_ref"].to_numpy(),
                merged[f"{column}_new"].to_numpy(),
            )
        np.testing.assert_allclose(
            merged["direction_deg_ref"].to_numpy(),
            merged["direction_deg_new"].to_numpy(),
            rtol=1e-12, atol=1e-9, equal_nan=True,
        )

    def test_a_wrapping_bin_agrees_with_the_loop(self, tmp_path) -> None:
        """The case a scalar mean gets wrong: reports either side of north."""
        observations = pd.DataFrame({
            "station": ["AAA"] * 3,
            "timestamp": pd.to_datetime([
                "2020-01-01 00:05", "2020-01-01 00:25", "2020-01-01 00:45",
            ]),
            "wind_mps": [8.0, 9.0, 7.0],
            "gust_mps": [12.0, 13.0, 11.0],
            "direction_deg": [350.0, 10.0, 355.0],
        })
        reference = self._by_loop(observations, "1h")
        actual = asos.resample_regular(observations, freq="1h")
        assert actual["direction_deg"].iloc[0] == pytest.approx(
            reference["direction_deg"].iloc[0], abs=1e-9,
        )
        assert abs(actual["direction_deg"].iloc[0] - 180.0) > 90.0

    def test_a_bin_of_only_calm_reports_agrees_with_the_loop(
        self, tmp_path,
    ) -> None:
        observations = pd.DataFrame({
            "station": ["AAA"] * 2,
            "timestamp": pd.to_datetime(
                ["2020-01-01 00:05", "2020-01-01 00:35"],
            ),
            "wind_mps": [0.0, 0.0],
            "gust_mps": [0.0, 0.0],
            "direction_deg": [0.0, 0.0],
        })
        reference = self._by_loop(observations, "1h")
        actual = asos.resample_regular(observations, freq="1h")
        assert np.isnan(reference["direction_deg"].iloc[0])
        assert np.isnan(actual["direction_deg"].iloc[0])
        # The calm reports are still COUNTED - they were observed.
        assert actual["reports"].iloc[0] == 2


@pytest.mark.unit
class TestTheHourlyPathRecoversAKnownEvent:
    """A squall with a known shape, read back through the whole wiring.

    The reader's own verification was against Isaias over New England and
    needed the live service. This is the same claim made offline: build
    observations whose peak is at a known hour, put them through the
    resampler, the adapter and the pipeline at hourly cadence, and check
    the model's peak lands on that hour rather than somewhere smeared.
    """

    @staticmethod
    def _storm() -> pd.DataFrame:
        """A quiet two days with a one-hour 40 m/s gust at noon on the 2nd."""
        stamps = pd.date_range("2020-08-01", "2020-08-02 23:00", freq="1h")
        rows = []
        for stamp in stamps:
            peak = stamp == pd.Timestamp("2020-08-02 12:00")
            rows.append({
                "station": "AAA",
                "timestamp": stamp,
                "wind_mps": 30.0 if peak else 5.0,
                "gust_mps": 40.0 if peak else 6.0,
                "direction_deg": 180.0,
            })
            if peak:
                # A SPECIAL inside the same hour, as the service issues when
                # conditions change abruptly - and the stronger report.
                rows.append({
                    "station": "AAA", "timestamp": stamp + pd.Timedelta("18min"),
                    "wind_mps": 33.0, "gust_mps": 46.0, "direction_deg": 185.0,
                })
        return pd.DataFrame(rows)

    def test_the_models_peak_lands_on_the_storm_hour(self) -> None:
        from hazard_platform.hazards.wind.config import WindHazardModelConfig
        from hazard_platform.hazards.wind.pipeline import WindHazardPipeline

        stations = pd.DataFrame({
            "station": ["AAA"], "latitude": [41.7], "longitude": [-71.4],
        })
        grid = pd.DataFrame({
            "h3_index_res9": ["cell"],
            "centroid_lat": [41.7], "centroid_lon": [-71.4],
        })
        panel = asos.wind_panel(self._storm(), grid, stations, freq="1h")
        support = grid.assign(
            h3_res7="p7", h3_res8="p8", grid_cell_id="c0", z0_m=0.1,
            slope_deg=2.0, distance_to_coast_km=5.0, marine_exposure=0.5,
            gust_factor=1.5,
        )
        config = WindHazardModelConfig()
        config.cadence.samples_per_day = 24.0
        config.gust.measured_column = "gust_speed_mps"
        gold = WindHazardPipeline(config).run(panel, support)

        worst = gold.loc[gold["dynamic_pressure_pa"].idxmax()]
        assert pd.Timestamp(worst["timestamp"]) == pd.Timestamp(
            "2020-08-02 12:00",
        )
        # The SPECIAL's 46 m/s is what the hour carries, not the routine
        # report's 40 - the resampler takes the peak of the bin.
        assert worst["gust_factor"] == pytest.approx(46.0 / 33.0, abs=1e-3)

    def test_the_same_storm_at_daily_cadence_loses_the_hour(self) -> None:
        """The contrast, stated as a measurement rather than asserted.

        A daily record cannot place the squall within the day; it can only
        say the day was bad. That is the resolution the hourly path buys,
        and it is separate from whether it buys SKILL at a county-day
        label - which ``examples/validate_wind_asos.py`` measures.
        """
        daily = asos.resample_regular(self._storm(), freq="D")
        assert len(daily) == 2
        worst = daily.loc[daily["gust_mps"].idxmax()]
        assert pd.Timestamp(worst["timestamp"]) == pd.Timestamp("2020-08-02")
        # The peak magnitude survives the daily aggregation; only its
        # TIMING is lost. That is why a daily peak-of-hourly is already a
        # better predictor than a daily mean.
        assert worst["gust_mps"] == pytest.approx(46.0)


@pytest.mark.unit
class TestProactiveTimeChunking:
    """Long windows are split BEFORE being asked for, not after failing.

    The split-and-retry path recovers from truncation, but it pays a full
    timeout per halving: a 12-station request over three and a half years
    spent five minutes being refused before the first halving began, and
    then repeated that at every level. Chunking up front means most
    requests simply succeed.
    """

    @staticmethod
    def _recorder(calls: list) -> callable:
        def serve(url, *, timeout_s):
            import re

            span = {
                k: int(re.search(f"{k}=([0-9]+)", url).group(1))
                for k in ("year1", "month1", "day1", "year2", "month2", "day2")
            }
            first = pd.Timestamp(
                year=span["year1"], month=span["month1"], day=span["day1"],
            )
            last = pd.Timestamp(
                year=span["year2"], month=span["month2"], day=span["day2"],
            )
            calls.append((first, last))
            return (
                "station,valid,sknt,gust,drct\n"
                f"PVD,{first:%Y-%m-%d} 00:51,10.00,,180.00\n"
                f"PVD,{last:%Y-%m-%d} 00:51,12.00,,190.00\n"
            )

        return serve

    def test_no_single_request_exceeds_the_window(
        self, tmp_path, monkeypatch,
    ) -> None:
        calls = []
        monkeypatch.setattr(asos, "_get", self._recorder(calls))
        asos.fetch_observations(
            ["PVD"], pd.Timestamp("2014-01-01"), pd.Timestamp("2017-12-31"),
            window_days=366, cache_dir=tmp_path,
        )
        assert len(calls) == 4, calls
        for first, last in calls:
            assert (last - first).days <= 366

    def test_the_chunks_cover_the_whole_window_without_a_gap(
        self, tmp_path, monkeypatch,
    ) -> None:
        """A gap would read as a quiet period, which is the whole risk."""
        calls = []
        monkeypatch.setattr(asos, "_get", self._recorder(calls))
        asos.fetch_observations(
            ["PVD"], pd.Timestamp("2015-03-01"), pd.Timestamp("2017-07-15"),
            window_days=200, cache_dir=tmp_path,
        )
        ordered = sorted(calls)
        assert ordered[0][0] == pd.Timestamp("2015-03-01")
        assert ordered[-1][1] == pd.Timestamp("2017-07-15")
        for (_, previous_end), (next_start, _) in zip(
            ordered, ordered[1:], strict=False,
        ):
            assert next_start == previous_end, "a gap between chunks"

    def test_boundary_days_are_not_double_counted(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Consecutive chunks share their boundary day by construction."""
        monkeypatch.setattr(asos, "_get", self._recorder([]))
        obs = asos.fetch_observations(
            ["PVD"], pd.Timestamp("2015-01-01"), pd.Timestamp("2017-01-01"),
            window_days=100, cache_dir=tmp_path,
        )
        assert obs.duplicated(subset=["station", "timestamp"]).sum() == 0

    def test_a_window_shorter_than_one_chunk_is_one_request(
        self, tmp_path, monkeypatch,
    ) -> None:
        calls = []
        monkeypatch.setattr(asos, "_get", self._recorder(calls))
        asos.fetch_observations(
            ["PVD"], pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06"),
            cache_dir=tmp_path,
        )
        assert len(calls) == 1

    def test_a_nonsense_window_raises(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="window_days"):
            asos.fetch_observations(
                ["PVD"], pd.Timestamp("2020-01-01"),
                pd.Timestamp("2020-02-01"), window_days=0, cache_dir=tmp_path,
            )


@pytest.mark.unit
class TestArchiveCoverage:
    """Stations that cannot answer are excluded before being assigned.

    Discovering them from an empty response works but is expensive: their
    counties have to be reassigned to a second-nearest station, which may
    itself never have been fetched, so the whole assignment has to be
    resolved in rounds.
    """

    @staticmethod
    def _stations() -> pd.DataFrame:
        return pd.DataFrame({
            "station": ["SPANS", "STARTS_LATE", "ENDED", "UNKNOWN", "OPEN"],
            "archive_begin": pd.to_datetime([
                "1998-01-01", "2016-06-01", "1990-01-01", None, "2000-01-01",
            ]),
            "archive_end": pd.to_datetime([
                None, None, "2012-01-01", None, None,
            ]),
        })

    def _covering(self):
        return asos.stations_covering(
            self._stations(), pd.Timestamp("2015-01-01"),
            pd.Timestamp("2017-12-31"),
        )

    def test_a_station_spanning_the_window_is_kept(self) -> None:
        assert "SPANS" in set(self._covering()["station"])

    def test_a_station_whose_record_STARTS_mid_window_is_dropped(self) -> None:
        """Its series would be NaN for the first half - and a NaN prefix in
        a wind record is indistinguishable from calm weather once it has
        been through a rolling window."""
        assert "STARTS_LATE" not in set(self._covering()["station"])

    def test_a_station_whose_record_ENDED_before_the_window_is_dropped(
        self,
    ) -> None:
        assert "ENDED" not in set(self._covering()["station"])

    def test_a_null_archive_end_means_still_reporting(self) -> None:
        assert "OPEN" in set(self._covering()["station"])

    def test_an_UNKNOWN_coverage_is_kept(self) -> None:
        """The field is absent often enough that excluding on it would
        discard working stations. An unknown coverage is not an absent one;
        those are caught by the empty-response path instead."""
        assert "UNKNOWN" in set(self._covering()["station"])

    def test_the_metadata_reader_surfaces_the_dates(self, tmp_path) -> None:
        (tmp_path / "RI_ASOS.geojson").write_text(GEOJSON_WITH_DATES)
        frame = asos.fetch_station_metadata(("RI_ASOS",), cache_dir=tmp_path)
        assert {"archive_begin", "archive_end", "online"} <= set(frame.columns)
        assert frame.loc[frame["station"] == "PVD", "archive_begin"].iloc[0] == (
            pd.Timestamp("1973-01-01")
        )
        # Null for a station still reporting, not a sentinel date.
        assert pd.isna(
            frame.loc[frame["station"] == "PVD", "archive_end"].iloc[0],
        )


@pytest.mark.unit
class TestAllowEmptyIsOptIn:
    """An empty archive is a silent data loss unless it was being probed."""

    def test_an_empty_response_raises_by_default(
        self, tmp_path, monkeypatch,
    ) -> None:
        monkeypatch.setattr(
            asos, "_get",
            lambda url, *, timeout_s: "station,valid,sknt,gust,drct\n",
        )
        with pytest.raises(RuntimeError, match="no observations"):
            asos.fetch_observations(
                ["PVD"], pd.Timestamp("2020-08-03"),
                pd.Timestamp("2020-08-06"), cache_dir=tmp_path,
            )

    def test_allow_empty_returns_an_empty_frame_with_the_right_columns(
        self, tmp_path, monkeypatch,
    ) -> None:
        """So a caller can concatenate it without a special case."""
        monkeypatch.setattr(
            asos, "_get",
            lambda url, *, timeout_s: "station,valid,sknt,gust,drct\n",
        )
        obs = asos.fetch_observations(
            ["PVD"], pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06"),
            allow_empty=True, cache_dir=tmp_path,
        )
        assert obs.empty
        assert {"station", "timestamp", "wind_mps", "gust_mps"} <= set(
            obs.columns,
        )


KT = asos.KNOTS_TO_MPS


def _series(station, values, *, start="2016-12-18 06:00", freq="20min"):
    """A station's wind series from (sknt, gust) pairs, in knots.

    ``None`` is a blank gust, which is what the archive sends when nothing
    gusty happened - NOT a zero.
    """
    stamps = pd.date_range(start, periods=len(values), freq=freq)
    return pd.DataFrame({
        "station": station,
        "timestamp": stamps,
        "wind_mps": [s * KT for s, _ in values],
        "gust_mps": [np.nan if g is None else g * KT for _, g in values],
    })


class TestQualityControl:
    """The archive is not quality-controlled and its errors sit at the top.

    Every case here is taken from the validation cache, not invented: WDG
    (Enid Woodring, OK) and EHA (Elkhart, KS) emit isolated sustained winds
    of 40-174 knots, and two rows carry gusts of 99 and 200 knots against
    sustained winds of 10 and 15.
    """

    def test_an_isolated_sustained_wind_with_no_gust_is_rejected(self) -> None:
        """WDG 2016-11-01: 174 kt between 17 kt neighbours, no gust."""
        frame = _series("WDG", [
            (11, None), (10, None), (9, None), (12, None), (8, None),
            (174, None),
            (10, None), (14, None), (11, None), (9, None), (12, None),
        ])
        clean, report = asos.quality_control(frame)
        assert report["sustained_no_gust"] == 1
        assert np.isnan(clean.loc[5, "wind_mps"])
        # Everything else is untouched - this is a surgical rejection.
        assert clean["wind_mps"].notna().sum() == len(frame) - 1

    def test_two_adjacent_corrupt_values_do_not_shield_each_other(self) -> None:
        """The case that defeats a pairwise neighbour test.

        WDG reported 67 kt at 12:50 and 127 kt at 13:50 on 2016-12-18. As
        each other's neighbour the ratios are 1.9 and 0.53, so a comparison
        against the adjacent observations clears BOTH. A rolling median over
        11 observations is unmoved by two contaminated ones.
        """
        frame = _series("WDG", [
            (11, None), (9, None), (6, None), (8, None), (7, None),
            (67, None), (127, None),
            (15, None), (7, None), (9, None), (11, None),
        ])
        clean, report = asos.quality_control(frame)
        assert report["sustained_no_gust"] == 2
        assert np.isnan(clean.loc[5, "wind_mps"])
        assert np.isnan(clean.loc[6, "wind_mps"])

    def test_a_real_convective_gust_is_kept(self) -> None:
        """A microburst is isolated too, which is why the gust is exempt.

        GLD 2017-06-28: 54 kt gust on a 15 kt mean, one observation, issued
        as a SPECIAL *because* it happened. An isolated-spike test on the
        gust series removes 19 of these to catch 2 bad ones.
        """
        frame = _series("GLD", [
            (12, None), (10, None), (13, None), (11, None), (14, None),
            (15, 54),
            (12, None), (10, None), (11, None), (13, None), (9, None),
        ])
        clean, report = asos.quality_control(frame)
        assert report["values_rejected"] == 0
        assert clean.loc[5, "gust_mps"] == pytest.approx(54 * KT)

    def test_a_gust_below_its_own_sustained_wind_blames_the_isolated_one(
        self,
    ) -> None:
        """WDG 2016-09-12: a 161 kt mean beside a 24 kt gust.

        A gust is the PEAK of the window the mean describes, so it cannot be
        lower. The local baseline says which of the two lies - here the mean
        is 8x its surroundings and the gust is ordinary.
        """
        frame = _series("WDG", [
            (18, 25), (20, 26), (19, 24), (21, 27), (20, 25),
            (161, 24),
            (20, 26), (18, 24), (19, 25), (20, 27), (21, 26),
        ])
        clean, report = asos.quality_control(frame)
        assert report["gust_below_sustained"] == 1
        assert np.isnan(clean.loc[5, "wind_mps"]), "the mean is the liar"
        assert clean.loc[5, "gust_mps"] == pytest.approx(24 * KT), (
            "the gust is ordinary for this station and must survive"
        )

    def test_a_gust_below_an_ordinary_sustained_wind_blames_the_gust(
        self,
    ) -> None:
        """WDG 2015-10-19: a 21 kt mean with a 2 kt gust.

        The mirror of the case above, and the reason the rule needs the
        baseline to resolve it rather than always blaming one field.
        """
        frame = _series("WDG", [
            (14, 20), (15, 21), (16, 22), (14, 20), (15, 21),
            (21, 2),
            (16, 22), (15, 20), (14, 21), (16, 23), (15, 22),
        ])
        clean, report = asos.quality_control(frame)
        assert report["gust_below_sustained"] == 1
        assert np.isnan(clean.loc[5, "gust_mps"]), "the gust is the liar"
        assert clean.loc[5, "wind_mps"] == pytest.approx(21 * KT)

    def test_an_extreme_gust_needs_a_supporting_mean(self) -> None:
        """HLC 2015-02-24: a 99 kt gust on a 10 kt mean.

        A 2-minute mean of 10 kt cannot contain a 99 kt peak. A 40 kt gust
        on a 3 kt mean CAN, and that ratio is larger - which is why the rule
        is gated on the gust's absolute size, not on the ratio alone.
        """
        frame = _series("HLC", [
            (10, None), (9, None), (8, None), (10, None), (9, None),
            (10, 99),
            (8, None), (9, None), (7, None), (10, None), (9, None),
        ])
        clean, report = asos.quality_control(frame)
        assert report["gust_unsupported"] == 1
        assert np.isnan(clean.loc[5, "gust_mps"])
        assert clean.loc[5, "wind_mps"] == pytest.approx(10 * KT)

    def test_a_high_gust_factor_on_a_small_gust_is_kept(self) -> None:
        """TQH 2014-10-02: 3 kt sustained, 40 kt gust - a ratio of 13.3.

        Identical to WDG's corrupt 15/200 as a ratio, and real. This is why
        a gust-factor ceiling alone cannot do the job.
        """
        frame = _series("TQH", [
            (4, None), (3, None), (5, None), (4, None), (3, None),
            (3, 40),
            (4, None), (5, None), (3, None), (4, None), (5, None),
        ])
        clean, report = asos.quality_control(frame)
        assert report["values_rejected"] == 0
        assert clean.loc[5, "gust_mps"] == pytest.approx(40 * KT)

    def test_a_sustained_windstorm_is_kept(self) -> None:
        """A genuine windstorm is NOT isolated - the baseline rises with it.

        This is what stops the rule deleting real high winds: 45 kt in the
        middle of a 40 kt event is 1.1x its baseline, not 3x.
        """
        frame = _series("DDC", [
            (38, None), (40, None), (42, None), (39, None), (41, None),
            (45, None),
            (43, None), (40, None), (38, None), (41, None), (39, None),
        ])
        clean, report = asos.quality_control(frame)
        assert report["values_rejected"] == 0
        assert clean["wind_mps"].notna().all()

    def test_a_duplicate_row_cannot_keep_a_rejected_value(self) -> None:
        """Overlapping cache windows duplicate rows, and the verdict must
        reach every copy.

        A NaN gust never equals itself, so de-duplicating on the whole row
        leaves these behind. An earlier version flagged only the first copy
        and left the archive maximum at exactly the 174 kt it removed.
        """
        frame = _series("WDG", [
            (11, None), (10, None), (9, None), (12, None), (8, None),
            (174, None),
            (10, None), (14, None), (11, None), (9, None), (12, None),
        ])
        doubled = pd.concat([frame, frame.iloc[[5]]], ignore_index=True)
        clean, _ = asos.quality_control(doubled)
        assert np.isnan(clean.loc[5, "wind_mps"])
        assert np.isnan(clean.loc[len(frame), "wind_mps"]), (
            "the duplicate carries the same corrupt value"
        )
        assert clean["wind_mps"].max() == pytest.approx(14 * KT)

    def test_quality_control_runs_before_the_gust_fallback(
        self, tmp_path, monkeypatch,
    ) -> None:
        """The ordering that decides whether this works at all.

        ``gust_mps`` is filled from the sustained wind where no gust was
        reported, so a corrupt sustained value is COPIED into the gust and
        becomes the day's peak. 20 of the corrupt values measured report no
        gust, so running the QC afterwards would clean the field nobody
        reads and leave the one the hazard does.
        """
        rows = ["station,valid,sknt,gust,drct"]
        speeds = [11, 10, 9, 12, 8, 174, 10, 14, 11, 9, 12]
        for i, s in enumerate(speeds):
            stamp = pd.Timestamp("2016-11-01 06:00") + pd.Timedelta(minutes=20 * i)
            rows.append(f"WDG,{stamp:%Y-%m-%d %H:%M},{s:.2f},,270.00")
        monkeypatch.setattr(asos, "_get", lambda url, *, timeout_s: "\n".join(rows) + "\n")
        obs = asos.fetch_observations(
            ["WDG"], pd.Timestamp("2016-11-01"), pd.Timestamp("2016-11-02"),
            cache_dir=tmp_path,
        )
        assert obs["gust_mps"].max() == pytest.approx(14 * KT), (
            "174 kt reached the gust column through the fallback"
        )
        assert obs["wind_mps"].max(skipna=True) == pytest.approx(14 * KT)

    def test_raw_feed_is_available_for_inspection(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Opting out must return the corruption, so it can be studied."""
        rows = ["station,valid,sknt,gust,drct"]
        speeds = [11, 10, 9, 12, 8, 174, 10, 14, 11, 9, 12]
        for i, s in enumerate(speeds):
            stamp = pd.Timestamp("2016-11-01 06:00") + pd.Timedelta(minutes=20 * i)
            rows.append(f"WDG,{stamp:%Y-%m-%d %H:%M},{s:.2f},,270.00")
        monkeypatch.setattr(asos, "_get", lambda url, *, timeout_s: "\n".join(rows) + "\n")
        obs = asos.fetch_observations(
            ["WDG"], pd.Timestamp("2016-11-01"), pd.Timestamp("2016-11-02"),
            cache_dir=tmp_path, quality_control_reports=False,
        )
        assert obs["wind_mps"].max() == pytest.approx(174 * KT)

    def test_missing_columns_raise(self) -> None:
        """Rather than silently returning the frame unchecked."""
        with pytest.raises(ValueError, match="quality_control needs"):
            asos.quality_control(pd.DataFrame({"station": ["A"]}))

    def test_an_empty_frame_is_returned_unchanged(self) -> None:
        """A station with no coverage is normal, not an error."""
        empty = _series("PVD", []).iloc[:0]
        clean, report = asos.quality_control(empty)
        assert clean.empty
        assert report["values_rejected"] == 0

    def test_the_report_names_the_offending_stations(self) -> None:
        """A single total hides that the faults are concentrated.

        In the validation archive WDG and EHA account for all but two of the
        rejections, which points at a sensor rather than at weather. An
        operator needs the station, not just the count.
        """
        bad = _series("WDG", [
            (11, None), (10, None), (9, None), (12, None), (8, None),
            (174, None),
            (10, None), (14, None), (11, None), (9, None), (12, None),
        ])
        fine = _series("PVD", [(12, 18)] * 11, start="2016-12-18 06:00")
        clean, report = asos.quality_control(
            pd.concat([bad, fine], ignore_index=True),
        )
        assert report["by_station"] == {"WDG": 1}
        assert clean["wind_mps"].notna().sum() == len(bad) + len(fine) - 1
