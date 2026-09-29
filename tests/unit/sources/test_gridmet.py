"""Tests for the gridMET reader (HTTP mocked / cached NetCDF fixture)."""

from __future__ import annotations

import contextlib
import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hazard_platform.orchestration.state_bbox import bbox_for_state
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.gridmet import (
    GRIDMET_VARIABLES,
    GridMETReader,
)


def _write_fixture_nc(path: Path, var: str, days: int = 3) -> None:
    """Stage a tiny gridMET-shaped NetCDF in the cache so no HTTP fires."""
    import xarray as xr

    data_var = {
        "tmmx": "daily_maximum_temperature",
        "tmmn": "daily_minimum_temperature",
        "pr": "precipitation_amount",
        "rmin": "daily_minimum_relative_humidity",
        "rmax": "daily_maximum_relative_humidity",
        "vs": "daily_mean_wind_speed",
        "th": "daily_mean_wind_direction",
        "srad": "daily_mean_shortwave_radiation_at_surface",
        "vpd": "daily_mean_vapor_pressure_deficit",
    }[var]

    dates = pd.date_range("2020-12-15", periods=days, freq="D")
    lats = np.array([41.1, 41.5])  # 2 cells, within RI bbox
    lons = np.array([-71.7, -71.3])

    if var in ("tmmn", "tmmx"):
        values = np.full((days, len(lats), len(lons)), 280.0)  # 280K ~ 6.85°C
    elif var == "pr":
        values = np.full((days, len(lats), len(lons)), 4.0)
    else:
        values = np.full((days, len(lats), len(lons)), 50.0)

    ds = xr.Dataset(
        data_vars={data_var: (("day", "lat", "lon"), values)},
        coords={"day": dates, "lat": lats, "lon": lons},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    ds.close()


@pytest.mark.unit
def test_variable_table_covers_all_gridmet_vars() -> None:
    # All 9 default variables map to a platform column + (optional) unit transform.
    assert set(GRIDMET_VARIABLES) == {
        "tmmn", "tmmx", "pr", "rmin", "rmax", "vs", "th", "srad", "vpd",
    }
    # Both temperatures use the Kelvin -> Celsius transform.
    assert GRIDMET_VARIABLES["tmmn"][1] == "kelvin_to_c"
    assert GRIDMET_VARIABLES["tmmx"][1] == "kelvin_to_c"


@pytest.mark.unit
def test_reader_reshape_from_cached_netcdf(tmp_path: Path) -> None:
    cache = SourceCache(root=tmp_path)
    reader = GridMETReader(cache=cache)
    ri = bbox_for_state("RI")
    request = ReadRequest(
        state=ri, start=_dt.date(2020, 12, 15), end=_dt.date(2020, 12, 17),
        variables=("tmmx", "pr"),
    )
    # Pre-stage the cache: one NetCDF per (var, year). With this in place the
    # reader skips HTTP entirely.
    for var in request.variables:
        path = reader._cache_path(var, 2020, request)
        _write_fixture_nc(path, var)

    df = reader.read(request)

    # 2 lats x 2 lons x 3 days = 12 rows in the long frame.
    assert len(df) == 12
    assert set(df["date"].unique()) == {
        _dt.date(2020, 12, 15), _dt.date(2020, 12, 16), _dt.date(2020, 12, 17),
    }
    # Kelvin -> Celsius applied; 280 K = 6.85 C.
    assert df["temperature_max_c"].between(6.5, 7.0).all()
    assert (df["precipitation_mm"] == 4.0).all()
    # CONUS-stable cell ids
    assert df["grid_cell_id"].str.startswith("g4k_").all()
    # source provenance stamped
    assert (df["source"] == "gridmet").all()


@pytest.mark.unit
def test_unknown_variable_raises(tmp_path: Path) -> None:
    cache = SourceCache(root=tmp_path)
    reader = GridMETReader(cache=cache)
    ri = bbox_for_state("RI")
    request = ReadRequest(
        state=ri, start=_dt.date(2020, 12, 15), end=_dt.date(2020, 12, 17),
        variables=("foo",),
    )
    with pytest.raises(ValueError, match="unknown gridMET variables"):
        reader.read(request)


@pytest.mark.unit
def test_url_template_carries_bbox_and_dates(tmp_path: Path, monkeypatch) -> None:
    """Verify the NCSS URL pulled for download matches our spec."""
    captured = {}

    class _FakeResponse:
        status_code = 200

        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def raise_for_status(self): pass
        def iter_content(self, chunk_size=1):
            yield b""

    def _fake_get(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _FakeResponse()

    monkeypatch.setattr("requests.get", _fake_get)

    cache = SourceCache(root=tmp_path)
    reader = GridMETReader(cache=cache)
    ri = bbox_for_state("RI")
    request = ReadRequest(
        state=ri, start=_dt.date(2020, 12, 15), end=_dt.date(2020, 12, 17),
        variables=("tmmx",),
    )
    # Force a download attempt by ensuring the cache is empty + zero-byte
    # detection. We don't care about the reshape here, only the URL.
    try:
        reader._fetch(request)
    except Exception:
        pass  # Reshape may fail because the file is empty; we only assert URL.

    assert "/grid/MET/tmmx/tmmx_2020.nc" in captured["url"]
    assert "north=42.019" in captured["url"]
    assert "south=41.095" in captured["url"]
    assert "west=-71.907" in captured["url"]
    assert "east=-71.12" in captured["url"]
    # The download covers the WHOLE YEAR, not the requested window, because
    # the cache key is (var, year, bbox) and says nothing about dates. When the
    # URL carried the request window instead, a 10-day run cached a 10-day file
    # and a later 30-day run over the same year and bbox hit that key and
    # silently reshaped 10 days of weather into a 30-day request - no error, the
    # hazards just ran on a third of the forcing. Found on a live Rhode Island
    # run. The download now matches what the key promises.
    assert "time_start=2020-01-01" in captured["url"]
    assert "time_end=2020-12-31" in captured["url"]
    assert "2020-12-15" not in captured["url"]
    # NetCDF3, not netcdf4: the live server answers a netcdf4 request with
    # HTTP 500 "-101: NetCDF: HDF error".
    assert "accept=netcdf&" in captured["url"] or captured["url"].endswith(
        "accept=netcdf",
    )
    # NCSS rejects a request with no variable ("No variables requested"), and
    # the name is the CF one, not the short name in the path.
    assert "var=air_temperature" in captured["url"]
    # Port 8443 is unreachable from many networks; 443 serves the same paths.
    assert ":8443" not in captured["url"]


def test_the_cache_key_matches_what_the_download_covers(tmp_path, monkeypatch) -> None:
    """Two windows in the same year must share a cache entry AND be valid.

    This is the regression guard for the defect above: sharing the entry is
    correct only because the entry now holds the whole year. If the URL ever
    goes back to carrying the request window, the two runs below would share a
    key while holding different data - and the second would silently get the
    first one's shorter window.
    """
    urls: list[str] = []

    class _FakeResponse:
        status_code = 200

        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def raise_for_status(self): pass
        def iter_content(self, chunk_size=1): yield b""

    monkeypatch.setattr(
        "requests.get", lambda url, **kw: (urls.append(url), _FakeResponse())[1],
    )
    reader = GridMETReader(cache=SourceCache(root=tmp_path))
    ri = bbox_for_state("RI")
    short = ReadRequest(state=ri, start=_dt.date(2020, 12, 22),
                        end=_dt.date(2020, 12, 31), variables=("tmmx",))
    long_ = ReadRequest(state=ri, start=_dt.date(2020, 12, 2),
                        end=_dt.date(2020, 12, 31), variables=("tmmx",))

    assert reader._cache_path("tmmx", 2020, short) == reader._cache_path(
        "tmmx", 2020, long_,
    )
    for request in (short, long_):
        with contextlib.suppress(Exception):
            reader._fetch(request)
    assert urls, "no download attempted"
    for url in urls:
        assert "time_start=2020-01-01" in url
        assert "time_end=2020-12-31" in url


def test_coverage_shortfall_is_reported(caplog) -> None:
    """A short frame must say so rather than pass silently."""
    reader = GridMETReader(cache=SourceCache(root=Path("/tmp")))
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2020-12-29", "2020-12-30", "2020-12-31"]).date,
    })
    request = ReadRequest(
        state=bbox_for_state("RI"), start=_dt.date(2020, 12, 2),
        end=_dt.date(2020, 12, 31),
    )
    with caplog.at_level("WARNING"):
        reader._assert_covers(frame, request)
    assert "coverage short" in caplog.text

