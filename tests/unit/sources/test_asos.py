"""Tests for the ASOS hourly surface-wind reader.

Two failures here are silent and both have been observed from the live
service: a large request comes back TRUNCATED mid-stream, and a blank gust
column reads as calm air if it is filled with zero rather than with the
sustained wind.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources import asos

#: Two stations, a few reports, exactly as the service formats them: a
#: header, blank gusts where none was notable, and an irregular cadence
#: because SPECIALs are interleaved with routine hourly reports.
CSV = (
    "station,valid,sknt,gust\n"
    "PVD,2020-08-04 00:51,10.00,\n"
    "PVD,2020-08-04 03:12,28.00,41.00\n"
    "PVD,2020-08-04 03:51,25.00,38.00\n"
    "PVD,2020-08-05 00:51,6.00,\n"
    "BID,2020-08-04 00:56,14.00,\n"
    "BID,2020-08-04 02:30,30.00,45.00\n"
)

GEOJSON = (
    '{"type":"FeatureCollection","features":['
    '{"type":"Feature","id":"PVD","geometry":{"type":"Point",'
    '"coordinates":[-71.4325,41.7219]},"properties":{"elevation":19.0}},'
    '{"type":"Feature","id":"BID","geometry":{"type":"Point",'
    '"coordinates":[-71.58,41.17]},"properties":{"elevation":33.0}}]}'
)


def _cached(tmp_path):
    """Seed the cache so no request is made."""
    start, end = pd.Timestamp("2020-08-03"), pd.Timestamp("2020-08-06")
    name = f"asos_PVD_2_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    (tmp_path / name).write_text(CSV)
    return start, end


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
    """The live service truncates a large chunked response mid-stream,
    surfacing as IncompleteRead. Returning what arrived would hand back a
    partial archive that is indistinguishable from a quiet period."""

    def test_a_failed_request_raises_and_names_the_fix(
        self, tmp_path, monkeypatch,
    ) -> None:
        from http.client import IncompleteRead

        def truncate(url, *, timeout_s):
            raise OSError(IncompleteRead(b"half a file"))

        monkeypatch.setattr(asos, "_get", truncate)
        with pytest.raises(RuntimeError, match="truncated"):
            asos.fetch_observations(
                ["PVD"], pd.Timestamp("2017-01-01"),
                pd.Timestamp("2018-01-01"), cache_dir=tmp_path,
            )

    def test_the_error_says_how_to_recover(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(
            asos, "_get",
            lambda url, *, timeout_s: (_ for _ in ()).throw(OSError("boom")),
        )
        with pytest.raises(RuntimeError, match="station_batch"):
            asos.fetch_observations(
                ["PVD"], pd.Timestamp("2017-01-01"),
                pd.Timestamp("2018-01-01"), cache_dir=tmp_path,
            )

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
