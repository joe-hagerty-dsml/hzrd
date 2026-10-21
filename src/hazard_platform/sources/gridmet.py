"""gridMET reader (4 km daily met forcing, CONUS).

Downloads one NetCDF per variable per year from the University of Idaho
THREDDS server's NCSS endpoint, server-side clipped to the requested
bounding box, then opens with xarray and reshapes to the canonical long
frame the foundation engines consume.

Reference: https://www.climatologylab.org/gridmet.html (Abatzoglou 2013).

Cache strategy: one NetCDF per (variable, year, bbox-hash) under
``$HZRD_CACHE_DIR/gridmet/``. Re-running the same state + date window is
a no-op after the first call.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.sources.base import ReadRequest, SourceReader
from hazard_platform.spatial.gridmet import (
    GRIDMET_ORIGIN_LAT,
    GRIDMET_ORIGIN_LON,
    GRIDMET_RESOLUTION_DEG,
)

logger = logging.getLogger(__name__)

# THREDDS NCSS base URL. NetCDF granules are at
#   /grid/MET/{var}/{var}_{year}.nc
# and the NCSS sub-setter understands ?north=&south=&east=&west=&time_start=&time_end=.
# Port 443, NOT 8443. The service is published on both, but the 8443
# endpoint is unreachable from many networks - including this sandbox, where a
# connect attempt hangs for 135 s and then fails, which is why the RI
# dashboards carried a "no THREDDS from this sandbox" note and synthesized
# their met instead. 443 works and serves the same NCSS paths.
THREDDS_BASE = (
    "https://thredds.northwestknowledge.net/thredds/ncss/grid/MET"
)

# gridMET short var -> (platform output column, unit transform).
# ``unit_transform`` is applied to the raw values; None means identity.
GRIDMET_VARIABLES: dict[str, tuple[str, str | None]] = {
    "tmmn": ("temperature_min_c", "kelvin_to_c"),
    "tmmx": ("temperature_max_c", "kelvin_to_c"),
    "pr":   ("precipitation_mm", None),
    "rmin": ("relative_humidity_min_pct", None),
    "rmax": ("relative_humidity_max_pct", None),
    "vs":   ("wind_speed_mps", None),
    "th":   ("wind_direction_deg", None),
    "srad": ("radiation_wm2", None),
    "vpd":  ("vpd_kpa", None),
}

#: The CF standard name each gridMET file uses for its single grid variable.
#: NCSS rejects a request with no ``var=`` ("No variables requested"), and the
#: name is the CF one rather than the short name in the path - so ``tmmx`` is
#: served as ``air_temperature``. Confirmed per file against
#: ``<dataset>.nc/dataset.xml``.
GRIDMET_CF_NAMES: dict[str, str] = {
    "tmmn": "air_temperature",
    "tmmx": "air_temperature",
    "pr": "precipitation_amount",
    "rmin": "relative_humidity",
    "rmax": "relative_humidity",
    "vs": "wind_speed",
    "th": "wind_from_direction",
    "srad": "surface_downwelling_shortwave_flux_in_air",
    "vpd": "mean_vapor_pressure_deficit",
}

DEFAULT_VARIABLES: tuple[str, ...] = tuple(GRIDMET_VARIABLES)


def _apply_unit(values: np.ndarray, transform: str | None) -> np.ndarray:
    if transform is None:
        return values
    if transform == "kelvin_to_c":
        return values - 273.15
    raise ValueError(f"unknown unit transform: {transform!r}")


def _years_in_range(start: _dt.date, end: _dt.date) -> list[int]:
    return list(range(start.year, end.year + 1))


def _lat_to_global_row(lat: float) -> int:
    return int(math.floor((lat - GRIDMET_ORIGIN_LAT) / GRIDMET_RESOLUTION_DEG))


def _lon_to_global_col(lon: float) -> int:
    return int(math.floor((lon - GRIDMET_ORIGIN_LON) / GRIDMET_RESOLUTION_DEG))


class GridMETReader(SourceReader):
    """Reader for the gridMET (METDATA) 4 km daily CONUS met archive."""

    source_name = "gridmet"

    def __init__(self, *, base_url: str = THREDDS_BASE, **kwargs) -> None:
        super().__init__(**kwargs)
        self.base_url = base_url.rstrip("/")

    # ------------------------------------------------------------------ fetch

    def _fetch(self, request: ReadRequest) -> list[tuple[str, int, Path]]:
        """Download (or hit cache) one NetCDF per (variable, year)."""
        variables = request.variables or DEFAULT_VARIABLES
        unknown = [v for v in variables if v not in GRIDMET_VARIABLES]
        if unknown:
            raise ValueError(
                f"unknown gridMET variables {unknown}; "
                f"known: {list(GRIDMET_VARIABLES)}"
            )

        out: list[tuple[str, int, Path]] = []
        for var in variables:
            for year in _years_in_range(request.start, request.end):
                path = self._cache_path(var, year, request)
                if not self.cache.has(path):
                    self._download(var, year, request, path)
                out.append((var, year, path))
        return out

    def _cache_path(self, var: str, year: int, request: ReadRequest) -> Path:
        key = {
            "var": var,
            "year": year,
            "bbox": request.state.as_dict(),
        }
        return self.cache.path_for(self.source_name, key, "nc")

    def _download(self, var: str, year: int, request: ReadRequest, path: Path) -> None:
        import requests

        # Fetch the WHOLE year the cache key claims, not the requested window.
        #
        # The key is (var, year, bbox) - it does not mention the date range -
        # while the URL used to carry time_start/time_end from the request. A
        # 10-day run therefore cached a 10-day file, and a later 30-day run
        # over the same year and bbox hit that key and silently reshaped 10
        # days of weather into a 30-day request. Nothing failed; the hazards
        # simply ran on a third of the forcing. Making the download match the
        # key removes the whole failure mode, and it improves reuse: any window
        # inside a year now hits the cache instead of redownloading.
        #
        # The cost is bounded - these are bbox subsets, not CONUS. A full year
        # of one variable over Rhode Island is well under a megabyte.
        y_start = _dt.date(year, 1, 1)
        y_end = min(_dt.date(year, 12, 31), _dt.date.today())
        if y_end < y_start:  # a year entirely in the future
            y_end = y_start

        # ``accept=netcdf`` (NetCDF3), not netcdf4: the server answers a
        # netcdf4 request with HTTP 500 and "-101: NetCDF: HDF error". The
        # reshape reads either, so there is nothing to gain by insisting.
        url = (
            f"{self.base_url}/{var}/{var}_{year}.nc"
            "?var={cf}"
            "&north={n}&south={s}&east={e}&west={w}"
            "&horizStride=1"
            "&time_start={ts}T00:00:00Z&time_end={te}T23:59:59Z"
            "&accept=netcdf"
        ).format(
            cf=GRIDMET_CF_NAMES[var],
            n=request.state.max_lat, s=request.state.min_lat,
            e=request.state.max_lon, w=request.state.min_lon,
            ts=y_start.isoformat(), te=y_end.isoformat(),
        )
        logger.info("gridMET download: %s/%s -> %s", var, year, path.name)
        self._download_with_retry(url, path, label=f"{var}/{year}")

    #: HTTP statuses that mean "ask again", not "you asked wrongly".
    #: THREDDS sits behind a proxy that returns 502 under load.
    TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

    #: Attempts per file, and the base of the backoff in seconds.
    MAX_ATTEMPTS = 5
    BACKOFF_BASE_S = 2.0

    def _download_with_retry(
        self, url: str, path: Path, *, label: str,
    ) -> None:
        """One file, retried through transient server failures.

        This exists because of a measured loss, not as a precaution. A
        validation fetch of 50 counties needs 9 variables x 4 years = 1800
        requests, and one of them came back **502 Proxy Error** forty
        minutes in. Without a retry that single flaky response discards the
        whole run; with one it costs two seconds.

        Only :data:`TRANSIENT_STATUSES` are retried. A 400 or a 404 means
        the request itself is wrong - a bad variable name, a bbox outside
        the grid - and repeating it just repeats the error more slowly.

        The partial file is written to ``.part`` and renamed only on a
        complete body, so an interrupted download can never be mistaken for
        a cached one on the next run.
        """
        import time

        import requests

        last: Exception | None = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                with requests.get(url, stream=True, timeout=600) as resp:
                    resp.raise_for_status()
                    tmp = path.with_suffix(path.suffix + ".part")
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            if chunk:
                                fh.write(chunk)
                    tmp.replace(path)
                    return
            except requests.HTTPError as exc:
                status = (
                    exc.response.status_code
                    if exc.response is not None else None
                )
                if status not in self.TRANSIENT_STATUSES:
                    raise
                last = exc
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = exc
            if attempt < self.MAX_ATTEMPTS:
                delay = self.BACKOFF_BASE_S * 2 ** (attempt - 1)
                logger.warning(
                    "gridMET %s: %s on attempt %d/%d; retrying in %.0fs",
                    label, type(last).__name__, attempt, self.MAX_ATTEMPTS,
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError(
            f"gridMET download of {label} failed {self.MAX_ATTEMPTS} times, "
            f"last error {type(last).__name__}: {last}. These are transient "
            "server failures, so this means the service is down rather than "
            "the request being wrong - the cache keeps everything already "
            "fetched, so re-running resumes."
        ) from last

    def read(self, request: ReadRequest) -> pd.DataFrame:
        """Fetch, reshape, then verify the window is actually covered."""
        frame = super().read(request)
        self._assert_covers(frame, request)
        return frame

    @staticmethod
    def _assert_covers(frame: pd.DataFrame, request: ReadRequest) -> None:
        """Warn loudly if the frame does not span the requested window.

        Belt and braces for the cache-key defect above: if a stale short file
        ever slips through again, this says so instead of letting the hazards
        run on partial forcing. A warning rather than an exception because a
        genuinely incomplete archive - the current year, or a gridMET
        publication lag of a day or two - is a real condition a caller may
        legitimately want to proceed with.
        """
        if frame.empty or "date" not in frame.columns:
            logger.warning("gridMET returned no rows for %s", request.state.code)
            return
        got_start, got_end = frame["date"].min(), frame["date"].max()
        expected_days = (request.end - request.start).days + 1
        got_days = frame["date"].nunique()
        if got_days < expected_days:
            logger.warning(
                "gridMET coverage short: asked %s..%s (%d days), got %s..%s "
                "(%d days) - check for a stale cache entry",
                request.start, request.end, expected_days,
                got_start, got_end, got_days,
            )

    # ---------------------------------------------------------------- reshape

    def _to_long_frame(
        self, artefacts: list[tuple[str, int, Path]], request: ReadRequest,
    ) -> pd.DataFrame:
        """Open every NetCDF, slice to [start, end], merge into a wide frame.

        Output columns:
            grid_cell_id, grid_row, grid_col, centroid_lat, centroid_lon,
            date, <every variable mapped to its platform name>,
            temperature_mean_c (derived).
        """
        import xarray as xr

        per_var: dict[str, list[pd.DataFrame]] = {}
        for var, _year, path in artefacts:
            out_col, transform = GRIDMET_VARIABLES[var]
            with xr.open_dataset(path) as ds:
                data_var = next(iter(ds.data_vars))
                sliced = ds[data_var].sel(
                    day=slice(
                        np.datetime64(request.start), np.datetime64(request.end)
                    )
                )
                values = _apply_unit(np.asarray(sliced.values), transform)
                lats = np.asarray(ds["lat"].values)
                lons = np.asarray(ds["lon"].values)
                times = pd.to_datetime(np.asarray(sliced["day"].values)).date
                # The file's OWN day range, before the window slice. The
                # slice is what comes back empty, so reporting it would say
                # only "nothing matched" - the useful fact is what the file
                # actually holds, which is how the 1900-01-01 stamps were
                # identified.
                file_days = pd.to_datetime(np.asarray(ds["day"].values))

            n_t, n_y, n_x = values.shape
            if n_y == 0 or n_x == 0:
                # gridMET is a LAND SURFACE dataset, so a bounding box that
                # falls entirely over water subsets to zero cells. That is a
                # real condition, not a failure - Essex County MA's gazetteer
                # centroid sits in coastal water - and the caller's job is to
                # skip the location.
                #
                # Previously this reached ``values.reshape(n_t, -1)`` and
                # raised "cannot reshape array of size 0", from inside the
                # READER. ``validate_hazards_storm_events`` carried a comment
                # claiming that case was "reported as a skip rather than left
                # to surface as a reshape error from inside a pipeline" - and
                # its ``if met.empty`` guard was unreachable, because the
                # reader raised before returning anything for it to inspect.
                logger.warning(
                    "gridMET %s/%s: the requested box subsets to zero cells "
                    "(%.4f..%.4f N, %.4f..%.4f E). gridMET covers land only, "
                    "so this box is most likely entirely over water; "
                    "returning no rows for the caller to skip.",
                    var, _year, request.state.min_lat, request.state.max_lat,
                    request.state.min_lon, request.state.max_lon,
                )
                continue
            if n_t == 0:
                # Space but no time is a different thing entirely, and it
                # must NOT be mistaken for the over-water case above: the
                # file covers land and holds no days in the window.
                #
                # This is how one corrupt cache file was finally identified.
                # A ``vpd/2017`` artefact held 365 steps ALL STAMPED
                # 1900-01-01, so slicing to the requested window returned
                # nothing, and the old code reached ``reshape`` and raised
                # "cannot reshape array of size 0". That surfaced for weeks
                # as a recurring "Essex County MA failed" warning which
                # ``validate_hazards_storm_events`` documented as a
                # coastal-water skip - a geographic explanation for a
                # corrupt download. One file in 30,582 was affected.
                held = (
                    f"holds {len(file_days)} step(s) stamped "
                    f"{file_days.min().date()}..{file_days.max().date()}"
                    if len(file_days)
                    else "holds no time axis at all"
                )
                raise RuntimeError(
                    f"gridMET {var}/{_year} returned {n_y}x{n_x} cells but "
                    f"zero time steps inside {request.start}..{request.end}; "
                    f"the file {held}. The box covers land, so this is not an "
                    "empty spatial subset - the cached file's time axis does "
                    "not match the year it claims. Delete it and re-fetch."
                )
            yy, xx = np.meshgrid(np.arange(n_y), np.arange(n_x), indexing="ij")
            tile = pd.DataFrame(
                {
                    "lat_idx": np.tile(yy.ravel(), n_t),
                    "lon_idx": np.tile(xx.ravel(), n_t),
                    "centroid_lat": np.tile(lats[yy].ravel(), n_t),
                    "centroid_lon": np.tile(lons[xx].ravel(), n_t),
                    "date": np.repeat(times, n_y * n_x),
                    out_col: values.reshape(n_t, -1).ravel(),
                }
            )
            per_var.setdefault(out_col, []).append(tile)

        if not per_var:
            return pd.DataFrame(
                columns=["grid_cell_id", "centroid_lat", "centroid_lon", "date"]
            )

        # Stack per-variable years, outer-join across variables on the key.
        combined: pd.DataFrame | None = None
        for col, tiles in per_var.items():
            stacked = (
                pd.concat(tiles, ignore_index=True)
                .drop_duplicates(["lat_idx", "lon_idx", "date"])
            )
            if combined is None:
                combined = stacked
            else:
                combined = combined.merge(
                    stacked[["lat_idx", "lon_idx", "date", col]],
                    on=["lat_idx", "lon_idx", "date"], how="outer",
                )

        assert combined is not None
        # Promote per-tile (lat_idx, lon_idx) to the CONUS-wide gridMET row/col
        # so cell IDs are stable across runs and matchable with the
        # spatial/gridmet master grid.
        combined["grid_row"] = combined["centroid_lat"].apply(_lat_to_global_row)
        combined["grid_col"] = combined["centroid_lon"].apply(_lon_to_global_col)
        combined["grid_cell_id"] = (
            "g4k_"
            + combined["grid_row"].astype(str)
            + "_"
            + combined["grid_col"].astype(str)
        )

        if {"temperature_min_c", "temperature_max_c"}.issubset(combined.columns):
            combined["temperature_mean_c"] = (
                combined["temperature_min_c"] + combined["temperature_max_c"]
            ) / 2.0
        if "relative_humidity_min_pct" in combined.columns and \
                "relative_humidity_max_pct" in combined.columns:
            combined["relative_humidity_mean_pct"] = (
                combined["relative_humidity_min_pct"]
                + combined["relative_humidity_max_pct"]
            ) / 2.0

        combined = combined.drop(columns=["lat_idx", "lon_idx"])
        return combined.sort_values(["date", "grid_cell_id"]).reset_index(drop=True)
