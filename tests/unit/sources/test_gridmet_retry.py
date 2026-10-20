"""gridMET downloads survive a transient server failure.

Not a precaution: a validation fetch of 50 counties needs 9 variables x 4
years = 1800 requests, and one came back **502 Proxy Error** forty minutes
in, discarding the whole run. A retry costs two seconds.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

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
