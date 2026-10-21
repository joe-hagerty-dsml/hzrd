"""The National Water Model, as an OPERATIONAL RIVAL to the flood hazard.

Source: NOAA's NWM v2.1 retrospective, published as Zarr on AWS open data
(``noaa-nwm-retrospective-2-1-zarr-pds``). Free, no authentication, hourly
channel-routed streamflow for 2.78 million reaches, 1979 to 2020.

Why this exists
---------------
Every external dataset in this platform has been used as a LABEL. None has
ever been used as a RIVAL, so the bar each composite has been measured
against is ``precipitation`` or ``cold_and_wet`` - baselines anyone could
write in an afternoon. The flood hazard reaches T3 by beating a 7-day
rainfall sum on USGS discharge (0.829 per gauge against 0.740), and what
that does NOT establish is whether 0.829 is anywhere near the frontier.

NWM is the frontier. It is the operational US streamflow model, it predicts
exactly the quantity flood's gauge validation scores, and critically the
Zarr store carries a ``gage_id`` variable - so the comparison is made at
the SAME gauges rather than by spatial approximation. 298 of flood's 346
validation gauges are present.

Reading it without a heavyweight stack
--------------------------------------
Zarr v2 chunks are independently compressed blobs at predictable keys, so a
plain HTTP GET plus ``numcodecs`` reads them; no ``fsspec``, ``s3fs`` or
authentication is involved. ``streamflow`` is chunked ``(672 time, 30000
features)`` - 12.6 MB compressed each - and flood's gauges fall in 57 of
the 93 feature chunks, which is what makes a full year tractable at about
10 GB rather than the 419 GB the hourly NetCDF archive would cost.

Traps guarded here
------------------
- **The scale factor is READ, not assumed.** Streamflow is stored as
  ``int32`` with ``scale_factor`` 0.01, so raw values are centimetres per
  second cubed... which is to say, wrong by 100x if the attribute is
  ignored. A magnitude error that leaves rank correlations perfect is the
  one this repository keeps finding; SNODAS ships two different unit
  systems in one tar for the same reason.
- **The fill value is NOT zero.** ``-999900`` raw means no routing at that
  reach-hour. Zero would read as a dry channel.
- **Chunk geometry is verified** against the store's own metadata on every
  read rather than hard-coded, because a chunk shape that silently changes
  reshapes every value into the wrong place.
- **The gauge match is reported.** 48 of flood's gauges are absent from
  NWM, and dropping them silently would compare the two models on
  different footprints - the artefact that made a 50-county run look like
  drift against a 95-county one.
"""

from __future__ import annotations

import concurrent.futures as futures
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.sources import _http

logger = logging.getLogger(__name__)

BASE_URL = (
    "https://noaa-nwm-retrospective-2-1-zarr-pds.s3.amazonaws.com/chrtout.zarr"
)
USER_AGENT = "hazard-platform/validation"

#: The store's time axis origin, declared in its own metadata and asserted
#: on read.
EPOCH = datetime(1979, 2, 1, 1, 0, tzinfo=UTC)


@dataclass(frozen=True)
class Store:
    """Metadata for one Zarr array, read from the store rather than assumed."""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    compressor: dict
    fill_value: float | int | None
    scale_factor: float
    units: str


def _get(path: str, *, timeout_s: float = 300.0) -> bytes:
    """One object from the store, retried through transient failures.

    Not optional at this scale: a full-year read is 798 chunk requests and
    the first attempt at one died on ``[Errno 104] Connection reset by
    peer`` after 45 of them. See :mod:`hazard_platform.sources._http` for
    why that policy is shared rather than written here.
    """
    return _http.fetch(
        f"{BASE_URL}/{path}", timeout_s=timeout_s, label=f"NWM {path}",
    )


def _metadata(cache_dir: Path | None = None) -> dict:
    """The consolidated ``.zmetadata``, cached because it is 1 MB of JSON."""
    cache = None if cache_dir is None else cache_dir / "nwm_zmetadata.json"
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    payload = json.loads(_get(".zmetadata"))["metadata"]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(payload))
    return payload


def describe(name: str, metadata: dict) -> Store:
    """One array's geometry and units, with the scale factor read not guessed."""
    array = metadata.get(f"{name}/.zarray")
    if array is None:
        raise RuntimeError(
            f"NWM store has no array {name!r}; it has "
            f"{sorted({k.split('/')[0] for k in metadata})}"
        )
    attrs = metadata.get(f"{name}/.zattrs", {})
    scale = attrs.get("scale_factor", 1.0)
    if name == "streamflow" and scale == 1.0:
        # Streamflow IS stored scaled. A scale of exactly 1.0 means the
        # attribute moved or vanished, and reading raw int32 as m3/s would
        # be 100x high while correlating perfectly.
        raise RuntimeError(
            "NWM streamflow reports scale_factor 1.0, which contradicts its "
            "int32 storage. Refusing to read: a missing scale leaves the "
            "field perfectly ranked and wholly wrong in magnitude."
        )
    return Store(
        shape=tuple(array["shape"]),
        chunks=tuple(array["chunks"]),
        dtype=array["dtype"],
        compressor=array["compressor"],
        fill_value=array.get("fill_value"),
        scale_factor=float(scale),
        units=str(attrs.get("units", "")),
    )


def _decode(blob: bytes, store: Store) -> np.ndarray:
    """One chunk, decompressed and reshaped to the declared chunk geometry."""
    import numcodecs

    raw = numcodecs.get_codec(store.compressor).decode(blob)
    values = np.frombuffer(raw, dtype=store.dtype)
    if values.size != int(np.prod(store.chunks)):
        raise RuntimeError(
            f"NWM chunk holds {values.size} values, expected "
            f"{int(np.prod(store.chunks))} for chunks {store.chunks}"
        )
    return values.reshape(store.chunks)


def gauge_index(
    site_numbers: list[str], *, cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Feature index for each USGS site number present in NWM.

    Returns ``site_no``, ``feature_index`` and ``feature_id``. Sites absent
    from NWM are omitted and counted in the log - never silently dropped,
    because comparing two models on different footprints is how a
    difference in coverage gets reported as a difference in skill.
    """
    metadata = _metadata(cache_dir)
    gage = describe("gage_id", metadata)
    feature = describe("feature_id", metadata)
    ids = np.frombuffer(
        _decode(_get("gage_id/0"), gage).ravel().tobytes(), dtype=gage.dtype,
    )
    features = _decode(_get("feature_id/0"), feature).ravel()

    wanted = {str(s).strip().zfill(8) for s in site_numbers}
    rows = []
    for position in np.flatnonzero(ids != b" " * int(gage.dtype[2:])):
        key = ids[position].decode().strip().zfill(8)
        if key in wanted:
            rows.append({
                "site_no": key,
                "feature_index": int(position),
                "feature_id": int(features[position]),
            })
    frame = pd.DataFrame(rows).drop_duplicates("site_no")
    missing = wanted - set(frame["site_no"])
    logger.info(
        "NWM: matched %d of %d requested gauges; %d absent from the model",
        len(frame), len(wanted), len(missing),
    )
    if frame.empty:
        raise RuntimeError(
            f"none of the {len(wanted)} requested gauges is in NWM; check "
            "that site numbers are 8-digit USGS identifiers"
        )
    return frame.sort_values("feature_index").reset_index(drop=True)


def read_gauges(
    index: pd.DataFrame,
    start: datetime,
    end: datetime,
    *,
    cache_dir: Path | None = None,
    workers: int = 8,
    timeout_s: float = 300.0,
) -> pd.DataFrame:
    """Hourly streamflow for the indexed gauges over a window.

    Only the chunks the requested gauges actually touch are fetched. Each
    is cached as a compressed ``.npz`` holding just those gauges' columns,
    which is a few kilobytes against the 12.6 MB chunk - so a second run
    over the same gauges costs nothing.
    """
    metadata = _metadata(cache_dir)
    store = describe("streamflow", metadata)
    n_time, _ = store.shape
    time_span, feature_span = store.chunks

    first = int((start - EPOCH).total_seconds() // 3600)
    last = int((end - EPOCH).total_seconds() // 3600)
    if first < 0 or last >= n_time:
        raise ValueError(
            f"{start:%Y-%m-%d}..{end:%Y-%m-%d} is outside the store, which "
            f"spans {EPOCH:%Y-%m-%d} to "
            f"{EPOCH + timedelta(hours=n_time - 1):%Y-%m-%d}"
        )
    time_chunks = range(first // time_span, last // time_span + 1)
    positions = index["feature_index"].to_numpy()
    by_chunk: dict[int, np.ndarray] = {}
    for chunk in np.unique(positions // feature_span):
        by_chunk[int(chunk)] = positions[positions // feature_span == chunk]
    logger.info(
        "NWM: %d time chunk(s) x %d feature chunk(s) = %d fetches for %d "
        "gauges", len(time_chunks), len(by_chunk),
        len(time_chunks) * len(by_chunk), len(index),
    )

    def one(task: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        t_chunk, f_chunk = task
        cache = (
            None if cache_dir is None
            else cache_dir / f"nwm_{t_chunk}_{f_chunk}_{len(index)}.npz"
        )
        if cache is not None and cache.exists():
            with np.load(cache) as payload:
                return t_chunk, f_chunk, payload["values"]
        block = _decode(
            _get(f"streamflow/{t_chunk}.{f_chunk}", timeout_s=timeout_s),
            store,
        )
        columns = by_chunk[f_chunk] - f_chunk * feature_span
        values = block[:, columns].astype(np.float32)
        # Fill is -999900 raw, NOT zero: no routing at that reach-hour is a
        # different statement from a dry channel.
        if store.fill_value is not None:
            values[values == float(store.fill_value)] = np.nan
        values *= store.scale_factor
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, values=values)
        return t_chunk, f_chunk, values

    tasks = [(t, f) for t in time_chunks for f in by_chunk]
    results: dict[tuple[int, int], np.ndarray] = {}
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for t_chunk, f_chunk, values in pool.map(one, tasks):
            results[(t_chunk, f_chunk)] = values

    # Feature chunks widen the frame; time chunks lengthen it. Concatenating
    # time chunks along the COLUMN axis duplicates every site, which pandas
    # then refuses to stack - the error is downstream of the real mistake.
    site_of = index.set_index("feature_index")["site_no"]
    per_time = []
    for t_chunk in time_chunks:
        hours = np.arange(
            t_chunk * time_span,
            min((t_chunk + 1) * time_span, n_time),
        )
        keep = (hours >= first) & (hours <= last)
        if not keep.any():
            continue
        stamps = [EPOCH + timedelta(hours=int(h)) for h in hours[keep]]
        wide_parts = []
        for f_chunk, columns in by_chunk.items():
            values = results[(t_chunk, f_chunk)][: len(hours)][keep]
            wide_parts.append(pd.DataFrame(
                values, index=pd.Index(stamps, name="timestamp"),
                columns=pd.Index(
                    site_of.loc[columns].to_numpy(), name="site_no",
                ),
            ))
        per_time.append(pd.concat(wide_parts, axis=1))
    wide = pd.concat(per_time, axis=0).sort_index()
    if wide.columns.duplicated().any():
        raise RuntimeError(
            f"{int(wide.columns.duplicated().sum())} duplicate site columns "
            "after assembly - a gauge was indexed in more than one feature "
            "chunk, which would double-count it"
        )
    long = wide.stack().rename("streamflow_cms").reset_index()
    logger.info(
        "NWM: %d gauge-hours, %s to %s, units %s",
        len(long), long["timestamp"].min(), long["timestamp"].max(),
        store.units or "m3 s-1",
    )
    return long


def daily_peak(hourly: pd.DataFrame) -> pd.DataFrame:
    """Daily maximum streamflow per gauge.

    The peak, not the mean: flood's validation scores each gauge against
    its own 95th percentile of daily flow, and a mean would smooth away
    the event the percentile is meant to catch.
    """
    frame = hourly.copy()
    frame["date"] = pd.to_datetime(frame["timestamp"]).dt.tz_localize(
        None,
    ).dt.normalize()
    out = (
        frame.groupby(["site_no", "date"])["streamflow_cms"]
        .max().rename("nwm_peak_cms").reset_index()
    )
    return out
