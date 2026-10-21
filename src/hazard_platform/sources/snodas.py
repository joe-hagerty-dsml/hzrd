"""SNODAS - the operational US snow analysis, as a RIVAL rather than a label.

Source: NOAA's National Operational Hydrologic Remote Sensing Center,
distributed by NSIDC as G02158. Free, no authentication, daily from 2003,
1 km masked CONUS grid.

Why this exists
---------------
Every external dataset in this platform is used as a LABEL - USDM, USGS
discharge, NADP, HURDAT2, ASOS, Storm Events. Not one has ever been used as
a RIVAL. So the bar each composite has been measured against is
``precipitation``, ``cold_and_wet``, ``wind_speed_max`` - baselines anyone
could write in an afternoon. "Beats a two-line baseline" and "competitive
with the state of the art" are different claims, and only the first has
ever been tested here.

SNODAS is the operational product for the quantity the snow hazard models.
Measured against Storm Events snow reports, the snow composite loses to
``cold_and_wet`` by 0.1479 with a 95% interval of [-0.1878, -0.1086] - a
resolved loss, not a power problem. What is unknown is where the frontier
is, and that is what an operational rival answers.

Products
--------
Each daily tar carries eight grids. The two that matter here are the
smallest and the largest:

=========  ==========================  =======  =====================
Code       Quantity                    Size     Role
=========  ==========================  =======  =====================
``01025``  precipitation, solid/liquid  0.8 MB  operational SNOWFALL
``11034``  snow water equivalent        4.6 MB  operational SWE
``11036``  snow depth                   7.1 MB
``11038``  snow melt runoff             2.1 MB
=========  ==========================  =======  =====================

Traps, each of a kind this repository has already been bitten by
----------------------------------------------------------------
- **The grid definition is READ, not assumed.** SNODAS ships masked and
  unmasked products with different extents, and a header that disagrees
  with the constants here raises rather than silently misplacing every
  value by a few hundred kilometres. Terrain reading taught this one: a
  server returned a different bbox than requested and put Colorado pixels
  209 km from where they belonged, without failing.
- **``-9999`` is no-data, not zero.** Outside the mask there is no snow
  measurement, which is a different statement from "no snow". Filling it
  with zero would invent dry ground over every ocean cell and bias any
  area average.
- **Units come from the header.** The field is ``Meters / 1000``, so
  int16 raw values are millimetres. Hard-coding a scale is how a model
  ends up 1000x off while still correlating perfectly.
- **A missing day is reported, never interpolated.** The archive has gaps.
  A silently filled gap in a snow accumulation series reads as a thaw.
- **THE FILE DATE IS NOT THE LOCAL DAY.** This is the trap that cost the
  most. Each daily product is a 24-hour total ENDING at 06Z, and the
  filename stamp is that end - ``...TS2019010205DP001`` is the window
  closing early on 2 January, which covers 06Z 1 Jan to 06Z 2 Jan. Across
  CONUS (UTC-5 to UTC-8) that window is almost entirely the LOCAL FIRST of
  January.

  Joined naively on the file date, SNODAS snowfall scored AUC 0.5517
  against Storm Events snow reports - barely above chance, which would have
  been reported as "the operational analysis cannot predict snow events".
  Shifted by one day it scores **0.9605**. A single day of misalignment was
  worth 0.41 of AUC and inverted the conclusion.

  So :func:`read_points` returns a ``date`` already converted to the local
  day the accumulation fell on, and keeps the original as ``file_date``.
  Every offset from -2 to +2 was measured to confirm -1 is a maximum rather
  than an improvement in the direction of whatever was tried first.
"""

from __future__ import annotations

import gzip
import io
import logging
import re
import tarfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.sources import _http

logger = logging.getLogger(__name__)

BASE_URL = "https://noaadata.apps.nsidc.org/NOAA/G02158/masked"
USER_AGENT = "hazard-platform/validation"

#: Masked CONUS grid, verified against the shipped header on 2019-01-02.
#: These are ASSERTED against every file read; see :func:`_check_header`.
N_COLS, N_ROWS = 6935, 3351
RESOLUTION_DEG = 0.00833333333333300
#: Centre of the north-west cell.
ORIGIN_LAT = 52.8708333333312
ORIGIN_LON = -124.729166666662
NO_DATA = -9999

#: Hours by which the file stamp leads the window's midpoint.
FILE_DATE_LEADS_LOCAL_DAYS = 1


@dataclass(frozen=True)
class Product:
    """One SNODAS field: its code, output name and physical units."""

    code: str
    column: str
    units: str
    #: Distinguishes the two 01025 members, which share a product code.
    member: str = ""


#: ``solid_precipitation_mm`` is the operational snowfall rival. SWE is the
#: state variable and a second, independent rival.
PRODUCTS: dict[str, Product] = {
    "snowfall": Product("01025", "solid_precipitation_mm", "mm", "SlL01"),
    "rainfall": Product("01025", "liquid_precipitation_mm", "mm", "SlL00"),
    "swe": Product("11034", "snow_water_equivalent_mm", "mm"),
    "depth": Product("11036", "snow_depth_mm", "mm"),
}


def _check_header(text: str, label: str) -> float:
    """Verify the grid definition and return the value-to-mm scale.

    Raises on any disagreement with the module constants. A SNODAS product
    whose grid differs is a different product, and reading it against
    these constants would misplace every value without failing.
    """
    def field(name: str) -> str:
        match = re.search(rf"{re.escape(name)}:\s*(\S+)", text)
        if match is None:
            raise RuntimeError(f"{label}: header has no {name!r} field")
        return match.group(1)

    cols, rows = int(field("Number of columns")), int(field("Number of rows"))
    if (cols, rows) != (N_COLS, N_ROWS):
        raise RuntimeError(
            f"{label}: grid is {cols}x{rows}, expected {N_COLS}x{N_ROWS}. "
            "This is a different SNODAS product (masked and unmasked have "
            "different extents) - reading it against these constants would "
            "misplace every value without failing."
        )
    x_res = float(field("X-axis resolution"))
    if abs(x_res - RESOLUTION_DEG) > 1e-9:
        raise RuntimeError(
            f"{label}: resolution {x_res} != {RESOLUTION_DEG}"
        )
    origin_lat = float(field("Benchmark y-axis coordinate"))
    origin_lon = float(field("Benchmark x-axis coordinate"))
    if (abs(origin_lat - ORIGIN_LAT) > 1e-6
            or abs(origin_lon - ORIGIN_LON) > 1e-6):
        raise RuntimeError(
            f"{label}: origin ({origin_lat}, {origin_lon}) != "
            f"({ORIGIN_LAT}, {ORIGIN_LON})"
        )
    units = re.search(r"Data units:\s*(.+)", text)
    if units is None:
        raise RuntimeError(f"{label}: header has no 'Data units' field")
    spelled = units.group(1).strip()
    # SNODAS DOES NOT USE ONE UNIT SYSTEM, and this is where that was
    # discovered. SWE ships as "Meters / 1000" while precipitation ships as
    # "Kilograms per square meter / 10" - so a scale hard-coded from the
    # SWE header would have made snowfall 100x too small while leaving it
    # perfectly correlated, which no magnitude-blind rank statistic would
    # ever have caught. The same shape as reading elemental sulphur where
    # sulphate was meant.
    #
    # Both forms convert to millimetres of water: a kilogram per square
    # metre IS a millimetre of water, so only the divisor differs.
    metres = re.search(r"Meters\s*/\s*([0-9.]+)", spelled)
    if metres is not None:
        return (1.0 / float(metres.group(1))) * 1000.0
    kg_per_m2 = re.search(
        r"Kilograms per square meter\s*/\s*([0-9.]+)", spelled,
    )
    if kg_per_m2 is not None:
        return 1.0 / float(kg_per_m2.group(1))
    raise RuntimeError(
        f"{label}: units {spelled!r} are neither 'Meters / N' nor "
        "'Kilograms per square meter / N'. The scale must not be guessed - "
        "a wrong one leaves the field perfectly correlated and wholly "
        "wrong in magnitude."
    )


def _tar_url(day: date) -> str:
    """Archive path for one day."""
    return (
        f"{BASE_URL}/{day:%Y}/{day.month:02d}_{day:%b}/"
        f"SNODAS_{day:%Y%m%d}.tar"
    )


def fetch_day(
    day: date,
    products: tuple[str, ...] = ("snowfall", "swe"),
    *,
    cache_dir: Path | None = None,
    timeout_s: float = 300.0,
) -> dict[str, np.ndarray] | None:
    """One day's grids, as ``{column: array}`` in millimetres.

    Returns ``None`` when the archive has no file for that day. The archive
    does have gaps, and a gap is reported rather than interpolated: a
    silently filled hole in a snow accumulation series reads as a thaw.

    Cached as a single compressed ``.npz`` per day holding only the
    requested products - about a tenth of the 21 MB tar, and it removes
    the download entirely on a re-run.
    """
    wanted = tuple(sorted(products))
    cache = (
        None if cache_dir is None
        else cache_dir / f"snodas_{day:%Y%m%d}_{'-'.join(wanted)}.npz"
    )
    if cache is not None and cache.exists():
        with np.load(cache) as payload:
            return {key: payload[key] for key in payload.files}

    patterns = {
        key: PRODUCTS[key].code + (PRODUCTS[key].member or "")
        for key in wanted
    }
    try:
        members = _members(day, patterns, timeout_s)
    except _Missing:
        logger.warning("SNODAS: no archive file for %s (404)", day)
        return None

    out: dict[str, np.ndarray] = {}
    for key in wanted:
        product = PRODUCTS[key]
        blobs = members[key]
        header = gzip.decompress(blobs["txt"]).decode("latin-1")
        scale = _check_header(header, f"SNODAS {day} {key}")
        raw = np.frombuffer(gzip.decompress(blobs["dat"]), dtype=">i2")
        if raw.size != N_ROWS * N_COLS:
            raise RuntimeError(
                f"SNODAS {day} {key}: {raw.size} values, expected "
                f"{N_ROWS * N_COLS}"
            )
        grid = raw.reshape(N_ROWS, N_COLS).astype(np.float32)
        # No-data becomes NaN, never zero. Outside the mask there is no
        # measurement, which is a different statement from "no snow", and
        # zero would invent dry ground over every masked cell.
        grid[raw.reshape(N_ROWS, N_COLS) == NO_DATA] = np.nan
        out[product.column] = grid * scale

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **out)
    return out


class _Missing(Exception):
    """The archive has no file for that day."""


#: Prefix sizes tried, in order, before falling back to the whole tar.
#:
#: The members are laid out precipitation first, then SWE, then depth, so
#: the cheap products sit at the front: snowfall and its header occupy the
#: first 1.7 MB of a 21.4 MB archive. A 2 MB range request therefore
#: replaces a 21.4 MB download - 10.7x less traffic - and the archive
#: offers no spatial subsetting, so bandwidth is the only lever there is.
#:
#: Verified rather than assumed: the value decoded from a 2.10 MB prefix is
#: identical to the one from the full file.
_PREFIX_BYTES: tuple[int, ...] = (2 << 20, 8 << 20, 16 << 20)


def _fetch_range(url: str, nbytes: int | None, timeout_s: float) -> bytes:
    """The first ``nbytes`` of ``url``, or all of it when ``None``.

    Retried through transient failures via the shared policy; a cold-season
    fetch is several hundred requests and the archive does reset
    connections.
    """
    headers = {}
    if nbytes is not None:
        headers["Range"] = f"bytes=0-{nbytes - 1}"
    blob = _http.fetch(
        url, headers=headers, timeout_s=timeout_s,
        label=url.rsplit("/", 1)[-1],
    )
    if blob is None:
        raise RuntimeError(f"no body for {url}")
    return blob


def _extract(blob: bytes, patterns: dict[str, str]) -> dict[str, dict]:
    """Wanted members from a possibly TRUNCATED tar.

    Streaming mode, because ``getmembers()`` walks to the end of the
    archive and a prefix has no end - it raises ``ReadError`` before
    returning anything, however early the wanted member sits.
    """
    found: dict[str, dict] = {}
    try:
        archive = tarfile.open(fileobj=io.BytesIO(blob), mode="r|")
        for member in archive:
            simple = member.name.replace("ssmv", "")
            for key, pattern in patterns.items():
                if pattern not in simple:
                    continue
                slot = found.setdefault(key, {})
                if member.name.endswith(".dat.gz"):
                    slot["dat"] = archive.extractfile(member).read()
                elif member.name.endswith(".txt.gz"):
                    slot["txt"] = archive.extractfile(member).read()
            if all(
                key in found and {"dat", "txt"} <= set(found[key])
                for key in patterns
            ):
                break
    except (tarfile.ReadError, EOFError):
        # Expected: the prefix ends mid-member. Whatever completed is
        # usable, and the caller escalates if something is still missing.
        pass
    return {
        key: slot for key, slot in found.items()
        if {"dat", "txt"} <= set(slot)
    }


def _members(
    day: date, patterns: dict[str, str], timeout_s: float,
) -> dict[str, dict]:
    """Wanted members for one day, fetching as little as possible."""
    url = _tar_url(day)
    for attempt, nbytes in enumerate((*_PREFIX_BYTES, None)):
        try:
            blob = _fetch_range(url, nbytes, timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise _Missing(str(day)) from exc
            if exc.code == 416 and nbytes is not None:
                # Requested range beyond the file: ask for all of it.
                continue
            raise RuntimeError(
                f"SNODAS {day}: HTTP {exc.code} from {url}"
            ) from exc
        found = _extract(blob, patterns)
        if set(found) == set(patterns):
            if attempt:
                logger.debug(
                    "SNODAS %s: needed %s prefix", day,
                    "full" if nbytes is None else f"{nbytes >> 20} MB",
                )
            return found
    raise RuntimeError(
        f"SNODAS {day}: members {sorted(set(patterns) - set(found))} not "
        f"found even in the complete archive. Members present: "
        f"{sorted(found)}"
    )


def grid_index(
    latitudes: np.ndarray, longitudes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of each point on the SNODAS grid.

    Points outside the grid get ``-1``, which :func:`read_points` turns
    into NaN rather than letting a negative index wrap around to the far
    edge - a silent 6,000 km error.
    """
    lat = np.asarray(latitudes, dtype=float)
    lon = np.asarray(longitudes, dtype=float)
    rows = np.rint((ORIGIN_LAT - lat) / RESOLUTION_DEG).astype(int)
    cols = np.rint((lon - ORIGIN_LON) / RESOLUTION_DEG).astype(int)
    outside = (rows < 0) | (rows >= N_ROWS) | (cols < 0) | (cols >= N_COLS)
    rows[outside] = -1
    cols[outside] = -1
    return rows, cols


def read_points(
    start: date,
    end: date,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    products: tuple[str, ...] = ("snowfall", "swe"),
    point_ids: list | None = None,
    months: tuple[int, ...] | None = None,
    cache_dir: Path | None = None,
    to_local_day: bool = True,
) -> pd.DataFrame:
    """SNODAS values at a set of points over a date range.

    The returned ``date`` is the LOCAL DAY the weather fell on, not the
    file stamp - see the module docstring. ``file_date`` carries the
    original. ``to_local_day=False`` returns the raw file dates, which is
    only correct for a caller doing its own conversion.

    ``months`` restricts the fetch, which matters because every day costs
    21 MB of download regardless of how few points are wanted - the
    archive offers no spatial subsetting. Snow work should pass the cold
    months rather than paying for July.

    Missing archive days are absent from the result and counted in the
    log, never filled.
    """
    rows, cols = grid_index(latitudes, longitudes)
    ids = (
        list(point_ids) if point_ids is not None
        else list(range(len(rows)))
    )
    if len(ids) != len(rows):
        raise ValueError(
            f"{len(ids)} point ids for {len(rows)} coordinates"
        )
    inside = rows >= 0
    if not inside.any():
        raise ValueError(
            "no requested point falls on the SNODAS grid; check the "
            "coordinate order (latitudes first)"
        )
    if (~inside).any():
        logger.warning(
            "SNODAS: %d of %d points fall outside the grid and will be NaN",
            int((~inside).sum()), len(rows),
        )

    records: list[dict] = []
    missing = 0
    day = start
    while day <= end:
        if months is not None and day.month not in months:
            day += timedelta(days=1)
            continue
        grids = fetch_day(day, products, cache_dir=cache_dir)
        if grids is None:
            missing += 1
            day += timedelta(days=1)
            continue
        row = {"date": pd.Timestamp(day)}
        for column, grid in grids.items():
            values = np.full(len(rows), np.nan, dtype=np.float32)
            values[inside] = grid[rows[inside], cols[inside]]
            row[column] = values
        for position, identifier in enumerate(ids):
            records.append({
                "date": row["date"], "point_id": identifier,
                **{c: float(row[c][position]) for c in grids},
            })
        day += timedelta(days=1)

    if missing:
        logger.warning(
            "SNODAS: %d day(s) absent from the archive between %s and %s; "
            "reported as missing rather than interpolated",
            missing, start, end,
        )
    if not records:
        raise RuntimeError(
            f"SNODAS returned nothing between {start} and {end}"
        )
    frame = pd.DataFrame(records).rename(columns={"date": "file_date"})
    if to_local_day:
        frame["date"] = frame["file_date"] - pd.Timedelta(
            days=FILE_DATE_LEADS_LOCAL_DAYS,
        )
    else:
        frame["date"] = frame["file_date"]
    columns = ["date", "file_date", "point_id"]
    return frame[columns + [c for c in frame.columns if c not in columns]]
