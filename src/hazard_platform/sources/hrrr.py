"""HRRR, as an OPERATIONAL RIVAL to the wind hazard.

Source: NOAA's High-Resolution Rapid Refresh, 3 km hourly CONUS analysis,
republished as Zarr on AWS open data (``hrrrzarr``, maintained by the
University of Utah). Free, no authentication.

Why this exists
---------------
Every external dataset in this platform has been used as a LABEL. The wind
composite has only ever been measured against ``wind_speed_max`` - a raw
gridMET column - and against ASOS observations. Neither tells you where the
frontier is. HRRR is the operational convective-scale model for exactly
this quantity, and at 3 km it resolves things a 4 km daily analysis cannot.

Why Zarr rather than GRIB2
--------------------------
The native HRRR archive is GRIB2, which needs ``eccodes`` - a C library,
and a dependency this project does not otherwise carry. ``hrrrzarr``
publishes the same fields as Zarr v2, so the chunks are readable with plain
HTTP plus ``numcodecs``, exactly as the NWM reader does. No GRIB, no
``fsspec``, no credentials.

What is read
------------
``10m_above_ground/WIND_max_fcst`` - the hourly MAXIMUM 10 m wind speed,
carrying ``cell_methods: "time: maximum"`` in its own metadata. That is the
right comparator for an observed peak gust and for wind damage; the
instantaneous ``UGRD``/``VGRD`` pair is not.

The grid is Lambert Conformal, and its parameters are READ from the
store's own ``grid/projparams.json`` rather than hard-coded - lon_0 is
published as 262.5 degrees east, which is -97.5, and writing one where the
other was meant would place every point several hundred kilometres away
without failing. Terrain reading taught that lesson here already.

Chunk economics
---------------
The field is 1059 x 1799 in 150 x 150 chunks of ``float16`` - about 45 kB
raw each, and 96 chunks cover CONUS. So a geographically compact footprint
costs very little per hour: Oklahoma and Kansas touch a handful of chunks,
where a CONUS-wide request would touch all 96. Point sampling should
therefore be done over a compact domain, and the chunk count is logged so
the cost is visible before it is paid.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.sources import _http

logger = logging.getLogger(__name__)

BASE_URL = "https://hrrrzarr.s3.amazonaws.com"

#: Hourly analysis, surface level. ``anl`` is the analysis; ``fcst`` would
#: be a forecast, which is a different claim.
LEVEL = "sfc"
ANALYSIS = "anl"

#: The field and the level it lives under.
VARIABLE = "WIND_max_fcst"
VAR_LEVEL = "10m_above_ground"

GRID_SHAPE = (1059, 1799)


@dataclass(frozen=True)
class Grid:
    """The HRRR projection and axes, read from the store."""

    proj: dict
    x: np.ndarray
    y: np.ndarray

    def to_index(
        self, latitudes: np.ndarray, longitudes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest grid row and column for each point; ``-1`` if outside."""
        from pyproj import CRS, Transformer

        crs = CRS.from_dict(self.proj)
        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        px, py = transformer.transform(
            np.asarray(longitudes, dtype=float),
            np.asarray(latitudes, dtype=float),
        )
        cols = np.searchsorted(self.x, px)
        rows = np.searchsorted(self.y, py)
        cols = np.clip(cols, 1, len(self.x) - 1)
        rows = np.clip(rows, 1, len(self.y) - 1)
        # searchsorted gives the insertion point; pick the nearer neighbour.
        cols = np.where(
            np.abs(px - self.x[cols - 1]) <= np.abs(px - self.x[cols]),
            cols - 1, cols,
        )
        rows = np.where(
            np.abs(py - self.y[rows - 1]) <= np.abs(py - self.y[rows]),
            rows - 1, rows,
        )
        outside = (
            (px < self.x.min()) | (px > self.x.max())
            | (py < self.y.min()) | (py > self.y.max())
        )
        rows = np.where(outside, -1, rows)
        cols = np.where(outside, -1, cols)
        return rows.astype(int), cols.astype(int)


def _zarr_path(day: date, hour: int) -> str:
    """Store prefix for one hourly analysis."""
    stamp = f"{day:%Y%m%d}_{hour:02d}z_{ANALYSIS}"
    return f"{LEVEL}/{day:%Y%m%d}/{stamp}.zarr/{VAR_LEVEL}/{VARIABLE}"


def read_grid(*, cache_dir: Path | None = None) -> Grid:
    """Projection and axes, read from the store rather than assumed.

    The published ``lon_0`` is 262.5 degrees EAST. Writing -97.5 where
    262.5 was meant - or the reverse - is a few hundred kilometres of
    silent error, so the value is taken from the store and passed to pyproj
    unmodified.
    """
    cache = None if cache_dir is None else cache_dir / "hrrr_grid.npz"
    if cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as payload:
            return Grid(
                proj=json.loads(str(payload["proj"])),
                x=payload["x"], y=payload["y"],
            )
    proj = json.loads(_http.fetch(f"{BASE_URL}/grid/projparams.json"))
    # Any hour carries the axes; they are static.
    sample = _zarr_path(date(2020, 8, 4), 18)
    meta = json.loads(_http.fetch(f"{BASE_URL}/{sample}/.zmetadata"))["metadata"]
    axes = {}
    for name in ("projection_x_coordinate", "projection_y_coordinate"):
        spec = meta[f"{name}/.zarray"]
        axes[name] = _decode_chunk(
            _http.fetch(f"{BASE_URL}/{sample}/{name}/0"), spec,
        ).ravel()
    grid = Grid(proj=proj, x=axes["projection_x_coordinate"],
                y=axes["projection_y_coordinate"])
    if (len(grid.y), len(grid.x)) != GRID_SHAPE:
        raise RuntimeError(
            f"HRRR axes are {len(grid.y)}x{len(grid.x)}, expected "
            f"{GRID_SHAPE}. A different grid read against these constants "
            "would misplace every value without failing."
        )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, proj=json.dumps(proj), x=grid.x, y=grid.y)
    return grid


def _decode_chunk(blob: bytes, spec: dict) -> np.ndarray:
    """One Zarr chunk, decompressed and reshaped to its declared geometry."""
    import numcodecs

    raw = blob
    if spec.get("compressor"):
        raw = numcodecs.get_codec(spec["compressor"]).decode(blob)
    values = np.frombuffer(raw, dtype=spec["dtype"])
    chunks = tuple(spec["chunks"]) or (1,)
    if values.size != int(np.prod(chunks)):
        raise RuntimeError(
            f"HRRR chunk holds {values.size} values, expected "
            f"{int(np.prod(chunks))} for chunks {chunks}"
        )
    return values.reshape(chunks)


def read_points(
    start: date,
    end: date,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    hours: tuple[int, ...] = tuple(range(24)),
    point_ids: list | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Hourly maximum 10 m wind at a set of points.

    Only the 150x150 chunks the points fall in are fetched, so a compact
    footprint is cheap and a CONUS-wide one is not. The chunk count is
    logged before the fetch so the cost is visible.
    """
    grid = read_grid(cache_dir=cache_dir)
    rows, cols = grid.to_index(latitudes, longitudes)
    ids = list(point_ids) if point_ids is not None else list(range(len(rows)))
    if len(ids) != len(rows):
        raise ValueError(f"{len(ids)} ids for {len(rows)} coordinates")
    inside = rows >= 0
    if not inside.any():
        raise ValueError(
            "no requested point falls on the HRRR grid; check the "
            "coordinate order (latitudes first)"
        )
    touched = sorted({(int(r) // 150, int(c) // 150)
                      for r, c in zip(rows[inside], cols[inside], strict=True)})
    logger.info(
        "HRRR: %d point(s) touch %d of 96 chunks; %d hour(s) requested",
        int(inside.sum()), len(touched),
        ((end - start).days + 1) * len(hours),
    )

    records: list[dict] = []
    missing = 0
    day = start
    while day <= end:
        for hour in hours:
            cache = (
                None if cache_dir is None
                else cache_dir / f"hrrr_{day:%Y%m%d}_{hour:02d}_{len(ids)}.npz"
            )
            if cache is not None and cache.exists():
                with np.load(cache) as payload:
                    values = payload["values"]
            else:
                prefix = _zarr_path(day, hour)
                try:
                    meta = json.loads(_http.fetch(
                        f"{BASE_URL}/{prefix}/.zmetadata", none_on_404=True,
                    ) or b"null")
                except RuntimeError:
                    meta = None
                if not meta:
                    missing += 1
                    continue
                spec = meta["metadata"][f"{VAR_LEVEL}/{VARIABLE}/.zarray"]
                values = np.full(len(rows), np.nan, dtype=np.float32)
                for chunk_row, chunk_col in touched:
                    blob = _http.fetch(
                        f"{BASE_URL}/{prefix}/{VAR_LEVEL}/{VARIABLE}/"
                        f"{chunk_row}.{chunk_col}",
                        none_on_404=True,
                        label=f"HRRR {day:%Y%m%d}{hour:02d} "
                              f"{chunk_row}.{chunk_col}",
                    )
                    if blob is None:
                        continue
                    block = _decode_chunk(blob, spec).astype(np.float32)
                    here = (
                        inside
                        & (rows // 150 == chunk_row)
                        & (cols // 150 == chunk_col)
                    )
                    values[here] = block[
                        rows[here] % 150, cols[here] % 150,
                    ]
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache, values=values)
            stamp = datetime(day.year, day.month, day.day, hour)
            for position, identifier in enumerate(ids):
                records.append({
                    "timestamp": stamp, "point_id": identifier,
                    "hrrr_wind_max_ms": float(values[position]),
                })
        day += timedelta(days=1)

    if missing:
        logger.warning(
            "HRRR: %d hour(s) absent from the archive and reported as "
            "missing rather than interpolated", missing,
        )
    if not records:
        raise RuntimeError(f"HRRR returned nothing for {start}..{end}")
    return pd.DataFrame(records)


def daily_peak(hourly: pd.DataFrame) -> pd.DataFrame:
    """Daily maximum of the hourly maxima, per point."""
    frame = hourly.copy()
    frame["date"] = pd.to_datetime(frame["timestamp"]).dt.normalize()
    return (
        frame.groupby(["point_id", "date"])["hrrr_wind_max_ms"]
        .max().rename("hrrr_daily_peak_ms").reset_index()
    )
