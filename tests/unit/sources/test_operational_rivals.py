"""The three operational-rival readers: SNODAS, NWM and HRRR.

These exist because every external dataset in this platform had been used
as a LABEL and none as a RIVAL, so no composite had ever been compared with
an operational product - only with a two-line baseline.

The guards tested here are the ones whose absence stays invisible: a wrong
unit scale leaves a field perfectly ranked and wholly wrong in magnitude,
and a wrong projection parameter places every point hundreds of kilometres
away without raising.
"""

from __future__ import annotations

import gzip
import io
import tarfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hazard_platform.sources import _http, hrrr, nwm, snodas


def _snodas_header(
    units: str = "Meters / 1000.000000",
    cols: int = snodas.N_COLS,
    rows: int = snodas.N_ROWS,
) -> str:
    return "\n".join([
        f"Number of columns: {cols}",
        f"Number of rows: {rows}",
        f"X-axis resolution: {snodas.RESOLUTION_DEG}",
        f"Y-axis resolution: {snodas.RESOLUTION_DEG}",
        f"Benchmark x-axis coordinate: {snodas.ORIGIN_LON}",
        f"Benchmark y-axis coordinate: {snodas.ORIGIN_LAT}",
        f"Data units: {units}",
        "No data value: -9999.00000000000",
    ])


@pytest.mark.unit
class TestSnodasUnitsAreReadNotGuessed:
    """SNODAS ships TWO unit systems in one archive.

    SWE is ``Meters / 1000``; precipitation is ``Kilograms per square meter
    / 10``. Hard-coding the SWE scale would make snowfall 100x too small
    and leave it perfectly correlated - invisible to every rank statistic
    this platform uses. The guard was written to raise on an unrecognised
    form, and it caught exactly that on the first live read.
    """

    def test_metres_per_thousand_gives_millimetres(self) -> None:
        scale = snodas._check_header(_snodas_header(), "test")
        assert scale == pytest.approx(1.0)

    def test_kilograms_per_square_metre_per_ten_is_a_tenth(self) -> None:
        """A kilogram per square metre IS a millimetre of water, so only
        the divisor differs - and it differs by 100x from SWE's."""
        scale = snodas._check_header(
            _snodas_header("Kilograms per square meter / 10.000000"), "test",
        )
        assert scale == pytest.approx(0.1)

    def test_an_unknown_unit_form_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="must not be guessed"):
            snodas._check_header(_snodas_header("Furlongs / 3"), "test")

    def test_the_refusal_explains_why_guessing_is_dangerous(self) -> None:
        with pytest.raises(RuntimeError) as caught:
            snodas._check_header(_snodas_header("Furlongs / 3"), "test")
        assert "perfectly correlated" in str(caught.value)


@pytest.mark.unit
class TestSnodasGridIsVerified:
    def test_a_different_grid_size_is_refused(self) -> None:
        """Masked and unmasked SNODAS have different extents; reading one
        against the other's constants misplaces every value."""
        with pytest.raises(RuntimeError, match="different SNODAS product"):
            snodas._check_header(_snodas_header(cols=7000), "test")

    def test_a_shifted_origin_is_refused(self) -> None:
        header = _snodas_header().replace(
            f"Benchmark y-axis coordinate: {snodas.ORIGIN_LAT}",
            "Benchmark y-axis coordinate: 50.0",
        )
        with pytest.raises(RuntimeError, match="origin"):
            snodas._check_header(header, "test")

    def test_points_outside_the_grid_index_to_minus_one(self) -> None:
        """Not to a wrapped-around negative index, which would silently
        read a value 6,000 km away."""
        rows, cols = snodas.grid_index(
            np.array([39.25, 10.0, 60.0]), np.array([-106.29, -80.0, -100.0]),
        )
        assert rows[0] >= 0 and cols[0] >= 0
        assert rows[1] == -1 and cols[1] == -1
        assert rows[2] == -1 and cols[2] == -1

    def test_a_known_point_lands_in_the_interior(self) -> None:
        rows, cols = snodas.grid_index(
            np.array([39.25]), np.array([-106.29]),
        )
        assert 0 < rows[0] < snodas.N_ROWS
        assert 0 < cols[0] < snodas.N_COLS


@pytest.mark.unit
class TestSnodasTruncatedArchives:
    """A range request returns a prefix, which is a tar with no end."""

    @staticmethod
    def _tar(members: dict[str, bytes]) -> bytes:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, payload in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        return buffer.getvalue()

    def test_streaming_recovers_members_before_the_cut(self) -> None:
        grid = np.zeros((4, 4), dtype=">i2").tobytes()
        blob = self._tar({
            "us_ssmv01025SlL01T0024.dat.gz": gzip.compress(grid),
            "us_ssmv01025SlL01T0024.txt.gz": gzip.compress(b"hdr"),
            "us_ssmv11034tS__T0001.dat.gz": gzip.compress(grid),
            "us_ssmv11034tS__T0001.txt.gz": gzip.compress(b"hdr"),
        })
        found = snodas._extract(blob[: len(blob) // 2], {"snowfall": "01025SlL01"})
        assert "snowfall" in found
        assert {"dat", "txt"} <= set(found["snowfall"])

    def test_an_incomplete_member_is_not_returned(self) -> None:
        """Half a member is worse than none - it would decode to garbage."""
        grid = np.zeros((2000, 2000), dtype=">i2").tobytes()
        blob = self._tar({
            "us_ssmv11034tS__T0001.dat.gz": gzip.compress(grid),
            "us_ssmv11034tS__T0001.txt.gz": gzip.compress(b"hdr"),
        })
        found = snodas._extract(blob[:1024], {"swe": "11034"})
        assert found == {}


@pytest.mark.unit
class TestNwmScaleFactor:
    """Streamflow is int32 with scale_factor 0.01."""

    @staticmethod
    def _meta(scale: float | None) -> dict:
        attrs = {"units": "m3 s-1"}
        if scale is not None:
            attrs["scale_factor"] = scale
        return {
            "streamflow/.zarray": {
                "shape": [100, 200], "chunks": [50, 100], "dtype": "<i4",
                "compressor": {"id": "blosc"}, "fill_value": -999900,
            },
            "streamflow/.zattrs": attrs,
        }

    def test_the_scale_is_read_from_the_store(self) -> None:
        store = nwm.describe("streamflow", self._meta(0.01))
        assert store.scale_factor == pytest.approx(0.01)

    def test_a_scale_of_one_on_int_storage_is_refused(self) -> None:
        """Reading raw int32 as m3/s would be 100x high and perfectly
        ranked, so a vanished attribute must stop the read."""
        with pytest.raises(RuntimeError, match="perfectly ranked"):
            nwm.describe("streamflow", self._meta(1.0))

    def test_a_missing_attribute_is_also_refused(self) -> None:
        with pytest.raises(RuntimeError, match="perfectly ranked"):
            nwm.describe("streamflow", self._meta(None))

    def test_an_absent_array_names_what_is_available(self) -> None:
        with pytest.raises(RuntimeError, match="has no array"):
            nwm.describe("nope", self._meta(0.01))

    def test_a_chunk_of_the_wrong_size_is_refused(self) -> None:
        store = nwm.describe("streamflow", self._meta(0.01))
        import numcodecs

        short = numcodecs.get_codec({"id": "blosc"}).encode(
            np.zeros(10, dtype=np.int32),
        )
        with pytest.raises(RuntimeError, match="expected"):
            nwm._decode(short, store)


@pytest.mark.unit
class TestHrrrProjection:
    """The projection is read from the store, never hard-coded.

    ``lon_0`` is published as 262.5 degrees EAST. Writing -97.5 where 262.5
    was meant - or the reverse - is hundreds of kilometres of silent error.
    """

    @pytest.fixture(scope="class")
    def grid(self) -> hrrr.Grid:
        # The real axes, reconstructed from the published geometry rather
        # than fetched, so this test needs no network.
        proj = {"a": 6371229, "b": 6371229, "proj": "lcc",
                "lon_0": 262.5, "lat_0": 38.5, "lat_1": 38.5, "lat_2": 38.5}
        x = np.linspace(-2697520.0, 2696480.0, hrrr.GRID_SHAPE[1])
        y = np.linspace(-1587306.0, 1586694.0, hrrr.GRID_SHAPE[0])
        return hrrr.Grid(proj=proj, x=x, y=y)

    def test_the_central_meridian_lands_at_the_grid_centre(
        self, grid,
    ) -> None:
        """The strongest positional check available without a reference
        dataset: a point on the central meridian must sit on the grid's
        vertical centre line, because that is what a central meridian IS.

        Oklahoma City at -97.52 is 0.02 degrees off -97.5, and lands at
        column 899 of 1799 - the exact centre.
        """
        _, cols = grid.to_index(np.array([35.47]), np.array([-97.52]))
        centre = hrrr.GRID_SHAPE[1] // 2
        assert abs(int(cols[0]) - centre) <= 1, (
            f"a point on the central meridian landed at column {cols[0]}, "
            f"not the centre {centre} - the projection is wrong"
        )

    def test_latitude_ordering_is_not_inverted(self, grid) -> None:
        """A flipped y axis is the classic raster error and survives every
        magnitude check, so the direction is pinned explicitly.

        HRRR's projected y axis ASCENDS northward and the stored axis is
        ascending too, so a southern point gets the SMALLER row index.
        Verified against the projection itself: at the -97.5 central
        meridian, 25.5N projects to -1,457,628 m, 38.5N (the projection
        origin) to 0 m, and 47.0N to +948,789 m.

        The first version of this test asserted the opposite, on the
        unexamined habit that raster rows count down from the north-west
        corner - true of a GeoTIFF, not of these coordinate variables.
        """
        rows, _ = grid.to_index(
            np.array([25.5, 38.5, 47.0]), np.array([-97.5, -97.5, -97.5]),
        )
        assert rows[0] < rows[1] < rows[2], (
            f"rows {rows} are not ordered south-to-north; the y axis "
            "orientation is wrong"
        )
        # 38.5N is the projection origin, so it must sit mid-grid.
        assert abs(int(rows[1]) - hrrr.GRID_SHAPE[0] // 2) <= 2

    def test_a_point_outside_conus_is_minus_one(self, grid) -> None:
        rows, cols = grid.to_index(np.array([5.0]), np.array([-60.0]))
        assert rows[0] == -1 and cols[0] == -1

    def test_the_declared_grid_shape_is_asserted(self) -> None:
        assert hrrr.GRID_SHAPE == (1059, 1799)


@pytest.mark.unit
class TestTheSharedRetryPolicy:
    """One policy, because the same defect appeared in three readers.

    gridMET lost a 1,800-request run to one 502. NWM lost a 798-chunk run
    to a connection reset, in a reader written hours after the gridMET fix.
    SNODAS lost a 302-day run to an IncompleteRead.
    """

    def test_transient_exceptions_include_the_ones_that_bit(self) -> None:
        import http.client

        assert http.client.IncompleteRead in _http.TRANSIENT
        assert ConnectionResetError in _http.TRANSIENT

    def test_transient_statuses_include_the_proxy_error(self) -> None:
        assert 502 in _http.TRANSIENT_STATUS
        assert 503 in _http.TRANSIENT_STATUS

    def test_client_errors_are_not_transient(self) -> None:
        """A typo'd key must not become five requests."""
        assert 404 not in _http.TRANSIENT_STATUS
        assert 400 not in _http.TRANSIENT_STATUS

    def test_a_reset_then_a_success_returns_the_body(self, monkeypatch) -> None:
        calls = []

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"payload"

        def flaky(request, timeout=None):
            calls.append(request)
            if len(calls) == 1:
                raise ConnectionResetError(104, "Connection reset by peer")
            return _Response()

        monkeypatch.setattr(_http.urllib.request, "urlopen", flaky)
        monkeypatch.setattr(_http.time, "sleep", lambda _s: None)
        assert _http.fetch("https://x/y") == b"payload"
        assert len(calls) == 2

    def test_a_404_can_be_a_fact_rather_than_a_failure(
        self, monkeypatch,
    ) -> None:
        """Archives have gaps, but the CALLER decides that, not the fetcher."""
        import urllib.error

        def absent(request, timeout=None):
            raise urllib.error.HTTPError("u", 404, "gone", {}, None)

        monkeypatch.setattr(_http.urllib.request, "urlopen", absent)
        assert _http.fetch("https://x/y", none_on_404=True) is None
        with pytest.raises(RuntimeError, match="not a transient status"):
            _http.fetch("https://x/y")

    def test_giving_up_says_a_rerun_resumes(self, monkeypatch) -> None:
        def always_reset(request, timeout=None):
            raise ConnectionResetError(104, "reset")

        monkeypatch.setattr(_http.urllib.request, "urlopen", always_reset)
        monkeypatch.setattr(_http.time, "sleep", lambda _s: None)
        with pytest.raises(RuntimeError, match="re-running resumes"):
            _http.fetch("https://x/y", attempts=3)


@pytest.mark.unit
class TestDailyAggregationIsThePeak:
    """Peak, not mean - a mean smooths away the event being predicted."""

    def test_nwm_daily_peak_takes_the_maximum(self) -> None:
        hourly = pd.DataFrame({
            "timestamp": pd.date_range("2019-04-01", periods=48, freq="1h"),
            "site_no": ["01095503"] * 48,
            "streamflow_cms": np.where(
                np.arange(48) == 14, 9.0, 1.0,
            ),
        })
        daily = nwm.daily_peak(hourly)
        assert len(daily) == 2
        assert daily["nwm_peak_cms"].max() == pytest.approx(9.0)

    def test_hrrr_daily_peak_takes_the_maximum(self) -> None:
        hourly = pd.DataFrame({
            "timestamp": pd.date_range("2020-08-04", periods=24, freq="1h"),
            "point_id": ["OKC"] * 24,
            "hrrr_wind_max_ms": np.where(np.arange(24) == 18, 31.0, 4.0),
        })
        daily = hrrr.daily_peak(hourly)
        assert len(daily) == 1
        assert daily["hrrr_daily_peak_ms"].iloc[0] == pytest.approx(31.0)


@pytest.mark.unit
class TestSnodasFileDateIsNotTheLocalDay:
    """The costliest trap in this reader, and the one that inverted a result.

    SNODAS daily products are 24-hour totals ENDING at 06Z, and the
    filename stamp is that end. So the file for 2 January covers 06Z 1 Jan
    to 06Z 2 Jan, which across CONUS (UTC-5 to UTC-8) is almost entirely
    the LOCAL first of January.

    Joined on the file date, SNODAS snowfall scored AUC 0.5517 against
    Storm Events snow reports - near chance, and it would have been
    reported as "the operational snow analysis cannot predict snow
    events". Shifted one day it scores 0.9605. One day of misalignment was
    worth 0.41 AUC and reversed the conclusion.
    """

    def test_the_offset_is_one_day(self) -> None:
        assert snodas.FILE_DATE_LEADS_LOCAL_DAYS == 1

    def test_read_points_returns_the_local_day(self, monkeypatch) -> None:
        grid = np.full((snodas.N_ROWS, snodas.N_COLS), 5.0, dtype=np.float32)
        monkeypatch.setattr(
            snodas, "fetch_day",
            lambda day, products, cache_dir=None: {
                "solid_precipitation_mm": grid,
            },
        )
        frame = snodas.read_points(
            date(2019, 1, 2), date(2019, 1, 2),
            np.array([39.25]), np.array([-106.29]),
            products=("snowfall",), point_ids=["x"],
        )
        assert frame["file_date"].iloc[0] == pd.Timestamp("2019-01-02")
        assert frame["date"].iloc[0] == pd.Timestamp("2019-01-01")

    def test_the_file_date_is_retained_not_discarded(self, monkeypatch) -> None:
        """A caller reconciling against the archive needs the original."""
        grid = np.full((snodas.N_ROWS, snodas.N_COLS), 5.0, dtype=np.float32)
        monkeypatch.setattr(
            snodas, "fetch_day",
            lambda day, products, cache_dir=None: {
                "solid_precipitation_mm": grid,
            },
        )
        frame = snodas.read_points(
            date(2019, 1, 2), date(2019, 1, 2),
            np.array([39.25]), np.array([-106.29]),
            products=("snowfall",), point_ids=["x"],
        )
        assert "file_date" in frame.columns
        assert (frame["file_date"] - frame["date"]).iloc[0] == pd.Timedelta(
            days=1,
        )

    def test_the_conversion_can_be_switched_off(self, monkeypatch) -> None:
        """Only for a caller doing its own conversion."""
        grid = np.full((snodas.N_ROWS, snodas.N_COLS), 5.0, dtype=np.float32)
        monkeypatch.setattr(
            snodas, "fetch_day",
            lambda day, products, cache_dir=None: {
                "solid_precipitation_mm": grid,
            },
        )
        frame = snodas.read_points(
            date(2019, 1, 2), date(2019, 1, 2),
            np.array([39.25]), np.array([-106.29]),
            products=("snowfall",), point_ids=["x"], to_local_day=False,
        )
        assert frame["date"].iloc[0] == frame["file_date"].iloc[0]
