"""Tests for the gridMET reader (HTTP mocked / cached NetCDF fixture)."""

from __future__ import annotations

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
    assert "time_start=2020-12-15" in captured["url"]
    assert "time_end=2020-12-17" in captured["url"]
    assert "accept=netcdf4" in captured["url"]
