"""gridMET downloads survive a transient server failure.

Not a precaution: a validation fetch of 50 counties needs 9 variables x 4
years = 1800 requests, and one came back **502 Proxy Error** forty minutes
in, discarding the whole run. A retry costs two seconds.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from hazard_platform.sources.gridmet import GridMETReader


class _Response:
    """Minimal stand-in for a streamed ``requests`` response."""

    def __init__(self, status: int, body: bytes = b"netcdf-bytes") -> None:
        self.status_code = status
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"{self.status_code} Server Error")
            error.response = self
            raise error

    def iter_content(self, chunk_size: int = 0):
        yield self._body


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """The backoff is real; waiting for it in a unit test is not."""
    import time

    monkeypatch.setattr(time, "sleep", lambda _s: None)


@pytest.mark.unit
class TestTransientFailuresAreRetried:
    def test_a_502_then_a_200_writes_the_file(self, tmp_path, monkeypatch):
        """The exact failure that was observed from THREDDS."""
        attempts = []

        def flaky(url, **kwargs):
            attempts.append(url)
            return _Response(502 if len(attempts) == 1 else 200)

        monkeypatch.setattr(requests, "get", flaky)
        reader = GridMETReader()
        target = tmp_path / "vs_2017.nc"
        reader._download_with_retry("http://x", target, label="vs/2017")
        assert len(attempts) == 2
        assert target.read_bytes() == b"netcdf-bytes"

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_every_transient_status_is_retried(
        self, tmp_path, monkeypatch, status,
    ):
        attempts = []

        def flaky(url, **kwargs):
            attempts.append(url)
            return _Response(status if len(attempts) == 1 else 200)

        monkeypatch.setattr(requests, "get", flaky)
        GridMETReader()._download_with_retry(
            "http://x", tmp_path / "f.nc", label="vs/2017",
        )
        assert len(attempts) == 2

    def test_a_connection_error_is_retried(self, tmp_path, monkeypatch):
        attempts = []

        def flaky(url, **kwargs):
            attempts.append(url)
            if len(attempts) == 1:
                raise requests.ConnectionError("reset by peer")
            return _Response(200)

        monkeypatch.setattr(requests, "get", flaky)
        GridMETReader()._download_with_retry(
            "http://x", tmp_path / "f.nc", label="vs/2017",
        )
        assert len(attempts) == 2


@pytest.mark.unit
class TestPermanentFailuresAreNot:
    @pytest.mark.parametrize("status", [400, 401, 403, 404])
    def test_a_client_error_fails_at_once(self, tmp_path, monkeypatch, status):
        """A bad variable name or an out-of-grid bbox will not improve by
        being asked four more times; it just fails more slowly."""
        attempts = []

        def refuse(url, **kwargs):
            attempts.append(url)
            return _Response(status)

        monkeypatch.setattr(requests, "get", refuse)
        with pytest.raises(requests.HTTPError):
            GridMETReader()._download_with_retry(
                "http://x", tmp_path / "f.nc", label="vs/2017",
            )
        assert len(attempts) == 1


@pytest.mark.unit
class TestGivingUp:
    def test_it_stops_after_the_attempt_limit(self, tmp_path, monkeypatch):
        attempts = []

        def always_502(url, **kwargs):
            attempts.append(url)
            return _Response(502)

        monkeypatch.setattr(requests, "get", always_502)
        reader = GridMETReader()
        with pytest.raises(RuntimeError, match="failed 5 times"):
            reader._download_with_retry(
                "http://x", tmp_path / "f.nc", label="vs/2017",
            )
        assert len(attempts) == reader.MAX_ATTEMPTS

    def test_the_message_says_a_rerun_resumes(self, tmp_path, monkeypatch):
        """Because the cache keeps every file already fetched, which is the
        difference between restarting and starting over."""
        monkeypatch.setattr(
            requests, "get", lambda url, **kw: _Response(503),
        )
        with pytest.raises(RuntimeError, match="re-running resumes"):
            GridMETReader()._download_with_retry(
                "http://x", tmp_path / "f.nc", label="vs/2017",
            )


@pytest.mark.unit
class TestAPartialDownloadIsNeverCached:
    def test_a_failure_mid_body_leaves_no_file_at_the_real_path(
        self, tmp_path, monkeypatch,
    ):
        """An interrupted body must not be mistaken for a cached file.

        The write goes to ``.part`` and is renamed only once the body is
        complete, so a truncated download is absent rather than short - and
        absent is what makes the next run fetch it again.
        """
        class _Breaks(_Response):
            def iter_content(self, chunk_size: int = 0):
                yield b"half"
                raise requests.ConnectionError("dropped mid-body")

        attempts = []

        def flaky(url, **kwargs):
            attempts.append(url)
            return _Breaks(200) if len(attempts) == 1 else _Response(200)

        monkeypatch.setattr(requests, "get", flaky)
        target = tmp_path / "vs_2017.nc"
        GridMETReader()._download_with_retry(
            "http://x", target, label="vs/2017",
        )
        assert target.read_bytes() == b"netcdf-bytes"
        assert not list(tmp_path.glob("*.part"))


@pytest.mark.unit
class TestAnEmptySubsetIsDiagnosedNotReshaped:
    """An empty gridMET subset has two causes that must not be confused.

    A box entirely over water subsets to zero CELLS - gridMET covers land
    only - and the caller should skip that location. A file whose TIME axis
    does not reach the requested window is a corrupt artefact and must say
    so.

    Both used to reach ``values.reshape(n_t, -1)`` and raise "cannot
    reshape array of size 0 into shape (0,newaxis)", from inside the
    reader. That error was attributed in the validation harness to Essex
    County MA having a centroid over coastal water. It does not: its box
    holds 3x4 land cells and 48,216 rows. One cached ``vpd/2017`` file out
    of 30,582 held 365 time steps all stamped 1900-01-01, so the window
    sliced to nothing - a corrupt download wearing a geographic
    explanation.
    """

    @staticmethod
    def _dataset(tmp_path, *, days, n_y, n_x, name="vpd_2017.nc"):
        import xarray as xr

        path = tmp_path / name
        stamps = pd.to_datetime(days)
        data = np.zeros((len(stamps), n_y, n_x), dtype="float32")
        xr.Dataset(
            {"mean_vapor_pressure_deficit": (("day", "lat", "lon"), data)},
            coords={
                "day": stamps,
                "lat": np.linspace(42.0, 42.2, n_y) if n_y else np.array([]),
                "lon": np.linspace(-71.0, -70.8, n_x) if n_x else np.array([]),
            },
        ).to_netcdf(path)
        return path

    @staticmethod
    def _request():
        from hazard_platform.sources.base import ReadRequest

        class _Box:
            min_lat, max_lat, min_lon, max_lon = 42.0, 42.2, -71.0, -70.8

        return ReadRequest(
            state=_Box(), start=_dt.date(2017, 1, 1), end=_dt.date(2017, 12, 31),
        )

    def test_a_BOGUS_TIME_AXIS_raises_and_names_the_file(self, tmp_path):
        """The real Essex cause: 1900-stamped steps over real land cells."""
        path = self._dataset(
            tmp_path, days=["1900-01-01"] * 5, n_y=3, n_x=3,
        )
        reader = GridMETReader()
        with pytest.raises(RuntimeError) as caught:
            reader._to_long_frame([("vpd", 2017, path)], self._request())
        message = str(caught.value)
        assert "vpd/2017" in message
        assert "1900-01-01" in message
        assert "not an empty spatial subset" in message

    def test_an_OVER_WATER_box_returns_no_rows_instead(self, tmp_path):
        """The case the harness's skip guard is actually for.

        Zero cells is a real condition for a land-only dataset, so it must
        come back as an empty frame the caller can skip - not an exception,
        and not a reshape error.
        """
        path = self._dataset(
            tmp_path, days=pd.date_range("2017-01-01", periods=5), n_y=0, n_x=0,
        )
        frame = GridMETReader()._to_long_frame(
            [("vpd", 2017, path)], self._request(),
        )
        assert frame.empty

    def test_a_GOOD_file_is_unaffected(self, tmp_path):
        path = self._dataset(
            tmp_path, days=pd.date_range("2017-01-01", periods=5), n_y=3, n_x=4,
        )
        frame = GridMETReader()._to_long_frame(
            [("vpd", 2017, path)], self._request(),
        )
        assert len(frame) == 5 * 3 * 4
        assert "vpd_kpa" in frame.columns
