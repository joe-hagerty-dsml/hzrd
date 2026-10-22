"""Hourly and sub-hourly surface wind, from ASOS stations.

Source: Iowa State's Environmental Mesonet archive of ASOS/AWOS observations,
``mesonet.agron.iastate.edu/cgi-bin/request/asos.py`` - free, no
authentication, CSV over HTTP, back to the 1990s for most stations.

Why this exists
---------------
Every wind-consuming hazard here is written for hourly wind and fed daily
gridMET, which is a documented floor rather than a modelling choice: the wind
hazard's own validation note says its gust and duration terms "see a single
value where they expect 24". These are point OBSERVATIONS at roughly hourly
cadence, plus SPECIAL reports whenever conditions change abruptly.

What it is worth, measured on 182 Oklahoma and Kansas counties in 2017
against Storm Events, on one footprint so the numbers are comparable:

=====================================  ==========================
predictor                              Thunderstorm Wind AUC
=====================================  ==========================
daily gridMET ``wind_speed_max``       0.6310
ASOS hourly routine, max gust          0.7009
ASOS hourly **+ SPECIALs**, max gust   **0.7542**
daily gridMET precipitation            0.9304
=====================================  ==========================

So sub-hourly observation is worth about **+0.12 AUC** over a daily mean, and
most of the last step comes from the SPECIALs - which is unsurprising once
stated, because a SPECIAL is issued precisely when the weather changes
abruptly. On synoptic High and Strong Wind the gain is marginal instead,
0.9478 against gridMET's 0.9310, because a daily maximum already sees a
system that lasts all day.

AND THE LIMIT THIS DOES NOT LIFT
--------------------------------
Precipitation still beats every wind predictor on that label at 0.9304, and
the reason is spatial rather than temporal. Against the gust magnitude Storm
Events reports for each thunderstorm-wind event, a station's observed daily
maximum gust scores Spearman **+0.017** - and restricting to events whose
gust was MEASURED rather than estimated, at stations within 15 km, only
lifts it to **+0.060** on 131 events. A downburst is one to five kilometres
across and the nearest station is a median 19 km away, so it is usually not
in the storm. Finer time resolution cannot fix an instrument being in the
wrong place, and a 3 km model grid would not either.

Read that as scoping, not as a defect in the data: these observations
improve wind, and they do not make convective gust magnitude predictable.

Request traps
-------------
- **The server silently truncates a large response.** A whole-network,
  whole-year request returns a chunked body that stops mid-stream after a
  few megabytes, surfacing as ``IncompleteRead``. Requests are split into
  station batches to stay under it, and a batch that truncates anyway
  RAISES, naming the fix - it is not retried automatically, and the
  docstring said otherwise until it was checked against the code.
  Swallowing it would hand back a partial archive that looks complete.
- **The archive is NOT quality-controlled, and its errors land exactly where
  a wind hazard reads - the top of the distribution.** Two stations emit
  isolated sustained winds of 40-174 knots between 5-22 knot observations
  twenty minutes either side; the round-integer knot values (174, 150, 130,
  127) are the tell. :func:`quality_control` runs by default and BEFORE the
  gust fallback, because 20 of the 33 corrupt values report no gust and
  would otherwise be copied straight into the gust column. The hard part is
  not finding them: a genuine microburst is isolated too, so the test that
  removes them must not remove the convective gusts that ARE the signal.
  What separates them is that every real event carries a reported gust.
- **A missing gust is not a zero.** ASOS reports a gust only when it exceeds
  the sustained wind by enough to be notable, so a blank means "nothing
  gusty happened", and the sustained wind is the right fill. Filling with 0
  would say the air was still.
- **A cached response is keyed on what was REQUESTED**, not only on the
  stations and dates: the report types and the field list are part of the
  key. Routine-only and routine-plus-SPECIAL differ by half the rows, so
  sharing one cache entry would serve one request as the other.
- Speeds are KNOTS in the feed and metres per second here, and
  ``direction_deg`` is the METAR convention - degrees the wind blows FROM.
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import socket
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
NETWORK_URL = "https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"

USER_AGENT = "hazard-platform/validation"

KNOTS_TO_MPS = 1852.0 / 3600.0

#: QUALITY CONTROL. The archive is NOT quality-controlled, and the errors land
#: exactly where a wind hazard reads: the top of the distribution. Measured over
#: 2.65 M station-timestamps in the validation cache, two stations (WDG, Enid
#: Woodring OK, and EHA, Elkhart KS) emit isolated SUSTAINED winds of 40-174
#: knots flanked by 5-22 knot observations twenty minutes either side, and two
#: more rows carry gusts of 99 and 200 knots against sustained winds of 10 and
#: 15. The round-integer knot values - 174, 150, 130, 127, 115, 112 - are the
#: tell that these are transmission or sensor faults, not weather.
#:
#: THE HARD PART IS NOT FINDING THEM, IT IS NOT DELETING REAL CONVECTIVE GUSTS.
#: A genuine microburst appears in exactly ONE observation too, so an
#: isolated-spike test on the GUST series removes 19 real outflow gusts to
#: catch 2 bad ones - and those real ones are mostly SPECIALs, issued
#: *because* the gust happened. A gust-factor ratio cannot separate them
#: either: TQH reports 3 kt sustained with a 40 kt gust, a ratio of 13.3,
#: identical to WDG's corrupt 15/200. So the spike test runs on the SUSTAINED
#: series ONLY, where a value that rises and falls by 3x inside three hours is
#: not meteorology, and the gust is judged by a different rule (below).

#: WHAT THE QUALITY CONTROL IS WORTH, MEASURED. On the full 50-county
#: footprint - 54,201 county-days, 39 stations, 43 synoptic and 493
#: convective event-days - against the same harness run on the contaminated
#: series (54,224 rows, same event counts):
#:
#:   synoptic, 43 events        dAUC      dAP
#:   INDEX asos_hourly       -0.0021  +0.0044   (AP 0.0282 -> 0.0325)
#:   term asos_hourly press. -0.0021  +0.0038
#:   INDEX asos_daily        -0.0017  +0.0028
#:   raw ASOS peak gust      -0.0025  +0.0019
#:   raw ASOS peak sustained +0.0001  +0.0020
#:   INDEX gridmet_daily     +0.0001  +0.0001   <- control, untouched
#:
#:   convective, 493 events     dAUC      dAP
#:   raw ASOS peak gust      -0.0020  +0.0050
#:   raw ASOS peak sustained -0.0025  +0.0022
#:   INDEX asos_hourly       -0.0019  +0.0019
#:   INDEX asos_daily        -0.0019  +0.0018
#:   INDEX gridmet_daily     +0.0000  -0.0000   <- control, untouched
#:
#: IT TRADES ABOUT 0.002 OF AUC FOR A CONSISTENT GAIN IN AVERAGE PRECISION,
#: across all ten ASOS predictor-arm combinations and in both arms. That is
#: the expected signature of removing FALSE POSITIVES FROM THE TOP of a
#: ranking: average precision is dominated by the top, so it rises, while
#: AUC weights every threshold pair and barely notices. The gain is largest
#: on ``raw ASOS peak gust``, the field most directly contaminated. At base
#: rates of 0.079 % and 0.910 % average precision is the metric that matters
#: - ROC-AUC is insensitive to the base rate and can look healthy while the
#: top-ranked predictions are mostly wrong.
#:
#: The gridMET arms moving by 0.0000 is what makes this attributable. It also
#: disposes of the 23-row difference between the two footprints (QC NaNs drop
#: those county-days for a missing predictor): if changing the row set were
#: doing the work, the control would have moved too.
#:
#: AN EARLIER READING OF THIS SAID THE EFFECT WAS INDISTINGUISHABLE FROM
#: NOISE. That came from a 24-county run with 20 synoptic events, where the
#: average-precision deltas pointed in opposite directions on the two arms.
#: It was underpowered, not null - with 43 and 493 events the direction is
#: consistent everywhere. A null on 20 events is not a null.

#: Minimum sustained wind, knots, before the spike test will consider a value
#: at all. Ordinary gusty weather must never be a candidate.
QC_SPIKE_FLOOR_KT = 40.0

#: How far a sustained wind must exceed its larger neighbour to be a spike.
#: Measured, every flagged row sits at 4.4x or more and every retained real
#: event at or below 1.4x, so the 3.0 boundary is not near anything.
QC_SPIKE_RATIO = 3.0

#: Observations in the rolling-median baseline, and the minimum needed before
#: it will report a value at all. A median over 11 is unmoved by the two
#: adjacent corrupt values that defeat a pairwise neighbour comparison.
QC_BASELINE_WINDOW = 11
QC_BASELINE_MIN_PERIODS = 5

#: A gust above this is extraordinary enough to require a supporting sustained
#: wind; below it, a high gust factor is ordinary convective outflow and is
#: kept. 60 kt sits above the strongest retained real gust (70 kt occurs with a
#: 56 kt mean, which passes) and below the corrupt 99.
QC_GUST_EXTREME_KT = 60.0

#: An extraordinary gust must come with a mean at least this fraction of it.
#: A 2-minute mean of 10 kt cannot contain a 99 kt peak - the burst would have
#: to be momentary AND the rest of the window dead calm. Literature gust
#: factors over land run 1.3-1.8 with extremes near 3, so 4.0 only removes the
#: physically impossible; a 2020-derecho-class 106 kt gust on a 60 kt mean
#: (ratio 1.8) is kept.
QC_MAX_GUST_FACTOR = 4.0

#: Report types to request. 3 is the routine hourly METAR; 4 is the SPECIAL,
#: issued when conditions change abruptly - which is exactly the convective
#: gust a routine-only feed misses. Measured, including SPECIALs is worth
#: +0.05 AUC on Thunderstorm Wind and doubles the row count.
ROUTINE, SPECIAL = 3, 4
DEFAULT_REPORT_TYPES = (ROUTINE, SPECIAL)

#: Stations per request. The server truncates large chunked responses, and a
#: whole network for a whole year reliably exceeds it.
DEFAULT_STATION_BATCH = 12

#: Failures that mean "that response was too big to generate", and so are
#: worth retrying on a smaller request.
#:
#: ``IncompleteRead`` is the one that matters and it is the one that was
#: MISSING. It subclasses ``HTTPException`` and ``ValueError`` - neither
#: ``OSError`` nor ``URLError`` - so the original ``except (URLError,
#: OSError)`` written specifically to handle truncation never caught a
#: truncation, and the real failure propagated raw out of the reader. The
#: unit test did not notice because its fixture raised
#: ``OSError(IncompleteRead(...))``, wrapping the exception in the class the
#: handler was watching for. The fixture was shaped to the handler instead
#: of to the service.
TRUNCATION_ERRORS = (
    http.client.IncompleteRead,
    http.client.HTTPException,
    socket.timeout,
    TimeoutError,
)

#: Everything else: a bad station id, a DNS failure, a refused connection.
#: Splitting cannot help, so these fail immediately instead of generating
#: hundreds of doomed sub-requests.
REQUEST_ERRORS = (urllib.error.URLError, OSError)

#: Backstop on the split recursion. A one-station, one-day request is the
#: floor, which is about 9 halvings from a 3-year window.
MAX_SPLIT_DEPTH = 16

#: Longest window asked for in a single request, in days.
#:
#: Proactive, because :func:`_fetch_split` recovers from truncation at the
#: cost of a whole timeout per halving - a 12-station, 3.4-year request
#: spends five minutes being refused before the first halving even starts,
#: and then does it again at each level. Asking for a year at a time
#: instead means most requests simply succeed, and the split stays as the
#: fallback for the ones that do not. One year is also the natural
#: granularity for the cache: a run that extends its window by a year
#: re-requests only that year.
DEFAULT_WINDOW_DAYS = 366

#: Fields requested from the archive: sustained speed, gust, direction.
#: Part of the cache key, because changing it changes the columns returned.
DATA_FIELDS = ("sknt", "gust", "drct")

#: Tropical-storm force, the duration threshold the wind hazards count above.
TROPICAL_STORM_MPS = 17.49


def cache_name(
    batch: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    report_types: tuple[int, ...] = DEFAULT_REPORT_TYPES,
    fields: tuple[str, ...] = DATA_FIELDS,
) -> str:
    """Cache filename for one batch of stations over one window.

    Public so that a caller seeding the cache - a test, or a prefetch step -
    asks for the name instead of spelling it out. A hard-coded name that
    stops matching does not fail: it MISSES, and the reader then goes to the
    live service, so the test passes against real data while believing it
    used its fixture. That happened when the report types and field list
    were added to the key.

    The report types and the field list are part of the identity of the
    response, not incidental: routine-only and routine+SPECIAL differ by
    half the rows, and the field list determines the columns.
    """
    reports = "".join(str(t) for t in sorted(report_types))
    return (
        f"asos_{batch[0]}_{len(batch)}_{start:%Y%m%d}_{end:%Y%m%d}"
        f"_r{reports}_{'-'.join(fields)}.csv"
    )


def _get(url: str, *, timeout_s: float) -> str:
    """One request, raising rather than returning a truncated body."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read().decode("utf-8", "replace")


def fetch_station_metadata(
    networks: tuple[str, ...], *, cache_dir: Path | None = None,
    timeout_s: float = 60.0,
) -> pd.DataFrame:
    """Station id, position and elevation for one or more IEM networks.

    ``networks`` are IEM network codes such as ``"OK_ASOS"``.

    Includes ``archive_begin``, ``archive_end`` and ``online`` so that
    :func:`stations_covering` can exclude stations with no archive for the
    window BEFORE they are assigned to cells. Without that, a station that
    cannot answer is discovered only when its response comes back empty,
    and by then its cells have to be reassigned and re-fetched.
    """
    rows: list[dict] = []
    for network in networks:
        cache = None if cache_dir is None else cache_dir / f"{network}.geojson"
        if cache is not None and cache.exists():
            payload = cache.read_text()
        else:
            payload = _get(NETWORK_URL.format(network=network),
                           timeout_s=timeout_s)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(payload)
        for feature in json.loads(payload)["features"]:
            longitude, latitude = feature["geometry"]["coordinates"]
            properties = feature["properties"]
            rows.append({
                "station": feature["id"],
                "network": network,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "elevation_m": properties.get("elevation"),
                # The archive's own coverage dates. ``archive_end`` is null
                # for a station still reporting. Carried because assigning
                # a cell to a station that has no archive for the window
                # otherwise only shows up as an empty response much later.
                "archive_begin": pd.to_datetime(
                    properties.get("archive_begin"), errors="coerce",
                ),
                "archive_end": pd.to_datetime(
                    properties.get("archive_end"), errors="coerce",
                ),
                "online": bool(properties.get("online", True)),
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"no stations returned for networks {networks}")
    logger.info("ASOS: %d stations over %d networks", len(frame), len(networks))
    return frame


def _fetch_one(
    batch: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    report_types: tuple[int, ...],
    cache_dir: Path | None,
    timeout_s: float,
) -> str:
    """One request body, from cache when present."""
    cache = (
        None if cache_dir is None
        else cache_dir / cache_name(
            batch, start, end, report_types=report_types,
        )
    )
    if cache is not None and cache.exists():
        return cache.read_text()
    types = "".join(f"&report_type={t}" for t in report_types)
    url = (
        f"{ASOS_URL}?"
        + "&".join(f"station={s}" for s in batch)
        + "".join(f"&data={f}" for f in DATA_FIELDS)
        + f"&year1={start.year}&month1={start.month}&day1={start.day}"
        + f"&year2={end.year}&month2={end.month}&day2={end.day}"
        + "&tz=UTC&format=onlycomma&missing=empty" + types
    )
    payload = _get(url, timeout_s=timeout_s)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(payload)
    return payload


def _fetch_split(
    batch: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    report_types: tuple[int, ...],
    cache_dir: Path | None,
    timeout_s: float,
    depth: int = 0,
) -> list[str]:
    """One request, halved and retried if the server truncates it.

    The service cuts a large chunked response off mid-stream, and how large
    is "too large" is not a fixed size: a 12-station request over three and
    a half years died after 19.8 MB, while the reader's note recorded a
    whole network for a single year dying at about 6 MB. It behaves like a
    generation deadline rather than a byte cap, which means no fixed batch
    size is safe for an arbitrary window.

    So a truncated request is HALVED and retried - by stations first, then
    by time once a single station is left - until it succeeds or hits
    :data:`MAX_SPLIT_DEPTH`. Each piece is cached under its own key, so a
    window that had to be split stays split on the next run and costs
    nothing.

    Only :data:`TRUNCATION_ERRORS` are split. A bad station id or a refused
    connection fails immediately, because halving it would just reproduce
    the same failure twice at every level - hundreds of doomed requests for
    one typo.

    What is never done is return the bytes that arrived. A truncated
    archive is indistinguishable from a quiet period, and quiet periods are
    what this data is used to rule out.
    """
    try:
        return [_fetch_one(
            batch, start, end, report_types=report_types,
            cache_dir=cache_dir, timeout_s=timeout_s,
        )]
    except REQUEST_ERRORS as exc:
        raise RuntimeError(
            f"ASOS request for {len(batch)} station(s) "
            f"{start:%Y-%m-%d}..{end:%Y-%m-%d} failed "
            f"({type(exc).__name__}: {exc}). This is not a response-size "
            "failure, so splitting it would only repeat it - check the "
            "station ids, the date range and the service."
        ) from exc
    except TRUNCATION_ERRORS as exc:
        if depth >= MAX_SPLIT_DEPTH:
            raise RuntimeError(
                f"ASOS request for {len(batch)} station(s) "
                f"{start:%Y-%m-%d}..{end:%Y-%m-%d} still truncates after "
                f"{depth} halvings ({type(exc).__name__}: {exc}). Something "
                "other than response size is wrong."
            ) from exc
        if len(batch) > 1:
            half = len(batch) // 2
            logger.warning(
                "ASOS: %d stations %s..%s truncated (%s); splitting into "
                "%d + %d stations",
                len(batch), f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}",
                type(exc).__name__, half, len(batch) - half,
            )
            pieces = []
            for part in (batch[:half], batch[half:]):
                pieces.extend(_fetch_split(
                    part, start, end, report_types=report_types,
                    cache_dir=cache_dir, timeout_s=timeout_s,
                    depth=depth + 1,
                ))
            return pieces
        span_days = (end - start).days
        if span_days > 1:
            middle = start + pd.Timedelta(days=span_days // 2)
            logger.warning(
                "ASOS: station %s %s..%s truncated (%s); splitting the "
                "window at %s",
                batch[0], f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}",
                type(exc).__name__, f"{middle:%Y-%m-%d}",
            )
            pieces = []
            for first, last in ((start, middle), (middle, end)):
                pieces.extend(_fetch_split(
                    batch, first, last, report_types=report_types,
                    cache_dir=cache_dir, timeout_s=timeout_s,
                    depth=depth + 1,
                ))
            return pieces
        raise RuntimeError(
            f"ASOS request for station {batch[0]} over the single day "
            f"{start:%Y-%m-%d} was truncated "
            f"({type(exc).__name__}: {exc}) and cannot be split further. "
            "One station-day is not a large response, so this is no longer "
            "a size problem - check the station id and the service."
        ) from exc


def stations_covering(
    stations: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
) -> pd.DataFrame:
    """Stations whose archive spans the whole window.

    The whole window, not part of it: a station whose record begins
    half-way through would give its cells a series that is NaN for the
    first half, and a NaN prefix in a wind record is indistinguishable
    from calm weather once it has been through a rolling window.

    Stations with no stated ``archive_begin`` are KEPT. The field is
    missing often enough that excluding on it would discard working
    stations, and an unknown coverage is not an absent one - those are
    caught by the empty-response path instead.
    """
    begin = pd.to_datetime(stations.get("archive_begin"), errors="coerce")
    finish = pd.to_datetime(stations.get("archive_end"), errors="coerce")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    late = begin.notna() & (begin > start)
    # A null archive_end means "still reporting", so only a stated one can
    # fall short of the window.
    early = finish.notna() & (finish < end)
    keep = ~(late | early)
    dropped = int((~keep).sum())
    if dropped:
        logger.info(
            "ASOS: %d of %d stations have no archive covering "
            "%s..%s and were excluded before assignment",
            dropped, len(stations), f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}",
        )
    return stations[keep].reset_index(drop=True)


def fetch_observations(
    stations: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    report_types: tuple[int, ...] = DEFAULT_REPORT_TYPES,
    station_batch: int = DEFAULT_STATION_BATCH,
    window_days: int = DEFAULT_WINDOW_DAYS,
    allow_empty: bool = False,
    cache_dir: Path | None = None,
    timeout_s: float = 300.0,
    quality_control_reports: bool = True,
) -> pd.DataFrame:
    """Wind observations for a set of stations over a window.

    Requested in station batches AND in time chunks of at most
    ``window_days``, because the server truncates a large chunked response
    mid-stream. A chunk that truncates anyway is halved and retried rather
    than either failing the run or returning what arrived - see
    :func:`_fetch_split`.

    Returns ``station``, ``timestamp``, ``wind_mps``, ``gust_mps`` and
    ``direction_deg``, with ``gust_mps`` filled from the sustained wind
    where no gust was reported.

    ``quality_control_reports`` defaults to True and runs
    :func:`quality_control` BEFORE that fallback - the archive is not
    quality-controlled and its errors sit at the top of the distribution,
    which is where a wind hazard reads. Pass False only to inspect the raw
    feed; what it rejects is logged at WARNING on every run.

    ``direction_deg`` is the METAR convention the hazard pipelines already
    use - degrees the wind blows FROM. It is left as reported, including
    the 0 that accompanies a calm or variable wind, because substituting a
    direction for a wind that has none would be inventing one; the
    resampler drops those from its vector mean instead.

    Duplicate rows are removed. Chunking and splitting both request a
    boundary day twice, once as each neighbour's endpoint, and the service
    returns it in full both times - so without this the boundary days would
    carry double the reports, which the resampler would read as a real
    change in observation density rather than an artefact of how the
    request was issued.
    """
    if not stations:
        raise ValueError("no stations requested")
    if window_days < 1:
        raise ValueError(f"window_days must be at least 1, got {window_days}")
    chunks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    chunk_start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.Timedelta(days=window_days), end)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end
    if not chunks:
        chunks = [(pd.Timestamp(start), end)]
    frames: list[pd.DataFrame] = []
    for index in range(0, len(stations), station_batch):
        batch = stations[index:index + station_batch]
        for first, last in chunks:
            for payload in _fetch_split(
                batch, first, last, report_types=report_types,
                cache_dir=cache_dir, timeout_s=timeout_s,
            ):
                frames.append(pd.read_csv(io.StringIO(payload)))

    obs = pd.concat(frames, ignore_index=True)
    before = len(obs)
    obs = obs.drop_duplicates(subset=["station", "valid"], ignore_index=True)
    if len(obs) < before:
        logger.info(
            "ASOS: dropped %d duplicate rows from overlapping request "
            "windows (%d -> %d)", before - len(obs), before, len(obs),
        )
    if obs.empty:
        if not allow_empty:
            raise RuntimeError(
                f"no observations returned for {len(stations)} stations over "
                f"{start:%Y-%m-%d}..{end:%Y-%m-%d}. If this request was "
                "probing which stations can answer, pass allow_empty=True; "
                "otherwise an empty archive here is a silent data loss.",
            )
        logger.warning(
            "ASOS: no observations for any of %d stations over %s..%s; "
            "returning empty because allow_empty was set",
            len(stations), f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}",
        )
        return pd.DataFrame(
            columns=["station", "timestamp", "wind_mps", "gust_mps",
                     "direction_deg"],
        )
    missing = [f for f in DATA_FIELDS if f not in obs.columns]
    if missing:
        raise RuntimeError(
            f"ASOS response is missing requested field(s) {missing}; got "
            f"{list(obs.columns)}. If this came from a cache written before "
            "DATA_FIELDS changed, delete the cache directory - the key now "
            "includes the field list, so this should not recur."
        )
    obs["timestamp"] = pd.to_datetime(obs["valid"], errors="coerce")
    obs = obs.dropna(subset=["timestamp"])
    sustained = pd.to_numeric(obs["sknt"], errors="coerce")
    gust = pd.to_numeric(obs.get("gust"), errors="coerce")
    direction = pd.to_numeric(obs.get("drct"), errors="coerce")
    out = pd.DataFrame({
        "station": obs["station"].astype(str),
        "timestamp": obs["timestamp"],
        "wind_mps": sustained * KNOTS_TO_MPS,
        # RAW here - still NaN where no gust was reported. The fallback to the
        # sustained wind happens AFTER quality control, because a corrupt
        # sustained value would otherwise be copied into the gust and become
        # the day's peak.
        "gust_mps": gust * KNOTS_TO_MPS,
        "direction_deg": direction,
    })
    if quality_control_reports:
        out, _ = quality_control(out)
    # A blank gust means no gust was notable, not that the air was still, so
    # it falls back to the sustained wind.
    out["gust_mps"] = out["gust_mps"].fillna(out["wind_mps"])
    logger.info(
        "ASOS: %d observations over %d stations, %s to %s",
        len(out), out["station"].nunique(),
        out["timestamp"].min().date(), out["timestamp"].max().date(),
    )
    return out


def quality_control(
    observations: pd.DataFrame,
    *,
    spike_floor_kt: float = QC_SPIKE_FLOOR_KT,
    spike_ratio: float = QC_SPIKE_RATIO,
    baseline_window: int = QC_BASELINE_WINDOW,
    baseline_min_periods: int = QC_BASELINE_MIN_PERIODS,
    gust_extreme_kt: float = QC_GUST_EXTREME_KT,
    max_gust_factor: float = QC_MAX_GUST_FACTOR,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Reject physically impossible wind reports, in place of the archive's.

    Takes a frame with ``station``, ``timestamp``, ``wind_mps`` and the RAW
    ``gust_mps`` - NaN where no gust was reported, NOT yet filled from the
    sustained wind. Returns the frame with rejected values set to NaN, and a
    count per rule.

    MUST RUN BEFORE THE GUST FALLBACK. ``gust_mps`` is filled from
    ``wind_mps`` where no gust was reported, so a corrupt sustained wind is
    copied into the gust and becomes the day's peak. 20 of the 33 corrupt
    sustained values measured report no gust - so running this after the
    fallback would clean the field nobody reads and leave the one the hazard
    does.

    THE PARTITION THAT MAKES THIS SAFE. A genuine strong wind comes with a
    reported gust: at 30-40 kt sustained, 2055 of 2164 observations have one.
    Above 60 kt that inverts - 20 blank against 6 reported - because the
    corrupt values are sustained winds with no gust beside them. So:

    1. **A gust cannot be weaker than the mean it is the peak of.** Purely
       definitional, no threshold; 13 violations in 500,033 pairs. Which of
       the pair is wrong is decided by the local baseline below - at WDG a
       161 kt mean sits beside a 24 kt gust and the mean is the liar, while a
       21 kt mean beside a 2 kt gust means the gust is.
    2. **A high sustained wind with NO gust reported, isolated from its own
       local baseline.** Every real event in the validation archive carries a
       gust, so requiring the gust to be ABSENT protects all of them by
       construction - including the convective outflows a magnitude test
       cannot distinguish.
    3. **An extraordinary gust needs a supporting mean.** Above
       ``gust_extreme_kt``, a gust more than ``max_gust_factor`` times the
       sustained wind cannot be real.

    THE BASELINE IS A ROLLING MEDIAN, NOT THE NEIGHBOURS. Comparing against
    the adjacent observations fails when two corrupt values are adjacent:
    WDG reports 67 kt at 12:50 and 127 kt at 13:50 on 2016-12-18, each
    shielding the other at a ratio of 1.9 and 0.53, and a pairwise test
    clears both. A median over ``baseline_window`` observations is unmoved by
    two contaminated ones and reads the true 7-8 kt.

    Rejected values become NaN, never 0.0 and never a row deletion: a value
    shown to be wrong is unknown, and a zero would claim the air was still.
    """
    required = {"station", "timestamp", "wind_mps", "gust_mps"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(
            f"quality_control needs {sorted(required)}; missing {sorted(missing)}"
        )
    if observations.empty:
        return observations.copy(), {
            "sustained_no_gust": 0, "gust_below_sustained": 0,
            "gust_unsupported": 0, "rows": 0, "values_rejected": 0,
            "by_station": {},
        }

    floor = spike_floor_kt * KNOTS_TO_MPS
    extreme = gust_extreme_kt * KNOTS_TO_MPS

    # The baseline and the verdicts are computed on ONE row per
    # station-timestamp, then joined back. Overlapping cache windows duplicate
    # rows, and a duplicate is its own neighbour - which is how an earlier
    # version left the maximum at exactly the 174 kt it was meant to remove.
    # Note a NaN gust never equals itself, so de-duplicating on the whole row
    # does not remove these; the key has to be the station and the timestamp.
    frame = observations.sort_values(["station", "timestamp"], kind="mergesort")
    one = frame.drop_duplicates(subset=["station", "timestamp"], keep="first")

    wind = one["wind_mps"].astype(float)
    gust = one["gust_mps"].astype(float)
    base = wind.groupby(one["station"].to_numpy(), sort=False).transform(
        lambda x: x.rolling(
            baseline_window, center=True, min_periods=baseline_min_periods,
        ).median()
    )
    isolated = base.notna() & (wind >= spike_ratio * np.maximum(base, 1e-9))

    # Rule 2: high, no gust reported, and isolated from its own baseline.
    sustained_bad = wind.notna() & (wind >= floor) & gust.isna() & isolated

    # Rule 1: the pair contradicts itself. The baseline says which one lies.
    contradiction = wind.notna() & gust.notna() & (gust < wind)
    sustained_bad = sustained_bad | (contradiction & isolated)
    gust_bad = contradiction & ~isolated

    # Rule 3: an extraordinary gust with no mean to support it.
    gust_bad = gust_bad | (
        gust.notna()
        & (gust > extreme)
        & (wind.isna() | (gust > max_gust_factor * wind.fillna(0.0)))
    )

    verdict = pd.DataFrame({
        "station": one["station"].to_numpy(),
        "timestamp": one["timestamp"].to_numpy(),
        "_wind_bad": sustained_bad.to_numpy(),
        "_gust_bad": gust_bad.to_numpy(),
    })
    out = observations.merge(verdict, on=["station", "timestamp"], how="left")
    out.index = observations.index
    reject_wind = out["_wind_bad"].fillna(False).to_numpy(dtype=bool)
    reject_gust = out["_gust_bad"].fillna(False).to_numpy(dtype=bool)
    out = out.drop(columns=["_wind_bad", "_gust_bad"])
    out.loc[reject_wind, "wind_mps"] = np.nan
    out.loc[reject_gust, "gust_mps"] = np.nan

    report = {
        # distinct station-timestamps, not rows: duplicates share a verdict
        "sustained_no_gust": int((sustained_bad & gust.isna()).sum()),
        "gust_below_sustained": int(contradiction.sum()),
        "gust_unsupported": int(
            gust_bad.sum() - (contradiction & ~isolated).sum()
        ),
        "rows": len(out),
        "values_rejected": int(reject_wind.sum() + reject_gust.sum()),
    }
    # Per-station counts, because the faults are not spread evenly: in the
    # validation archive two stations account for all but two of the
    # rejections. A station appearing here run after run has a sensor or a
    # feed problem worth looking at, which a single total would hide.
    culprits = (
        pd.Series(one["station"].to_numpy()[(sustained_bad | gust_bad).to_numpy()])
        .value_counts()
    )
    report["by_station"] = {str(k): int(v) for k, v in culprits.items()}
    if report["values_rejected"]:
        logger.warning(
            "ASOS quality control rejected %d value(s) across %d observations "
            "(%d distinct station-timestamps): %d sustained wind(s) >= %.0f kt "
            "with no gust reported and isolated from their own baseline, %d "
            "gust(s) below their own sustained wind, %d gust(s) too extreme "
            "for their mean. Rejected values are NaN, not zero. Worst "
            "station(s): %s.",
            report["values_rejected"], report["rows"],
            int(sustained_bad.sum() + gust_bad.sum()),
            report["sustained_no_gust"], spike_floor_kt,
            report["gust_below_sustained"], report["gust_unsupported"],
            ", ".join(f"{s} ({n})" for s, n in list(culprits.items())[:5]),
        )
    return out, report


def daily_wind(
    observations: pd.DataFrame, *,
    duration_threshold_mps: float = TROPICAL_STORM_MPS,
) -> pd.DataFrame:
    """Per station-day summary: peak, mean, and hours above a threshold.

    ``observations_above`` counts REPORTS, not hours, and is reported as such
    - ASOS cadence is irregular once SPECIALs are included, so converting a
    count to a duration would assume a spacing the feed does not have.
    """
    if observations.empty:
        raise ValueError("no observations to summarise")
    frame = observations.copy()
    frame["date"] = frame["timestamp"].dt.normalize()
    grouped = frame.groupby(["station", "date"])
    out = grouped.agg(
        peak_wind_mps=("wind_mps", "max"),
        peak_gust_mps=("gust_mps", "max"),
        mean_wind_mps=("wind_mps", "mean"),
        reports=("wind_mps", "size"),
    ).reset_index()
    above = (
        frame[frame["gust_mps"] >= duration_threshold_mps]
        .groupby(["station", "date"]).size().rename("observations_above")
    )
    out = out.merge(above, on=["station", "date"], how="left")
    out["observations_above"] = out["observations_above"].fillna(0).astype(int)
    return out


def nearest_station(
    latitudes: np.ndarray, longitudes: np.ndarray, stations: pd.DataFrame,
) -> pd.DataFrame:
    """Nearest station to each point, with the distance.

    The distance is the number to watch rather than a detail. Measured over
    Oklahoma and Kansas counties the median nearest station is 19 km away
    and the 90th percentile 44 km, which is fine for a synoptic wind field
    and hopeless for a downburst - the station is simply not in the storm.
    """
    from hazard_platform.sources.hurdat2 import _great_circle_km

    station_lat = stations["latitude"].to_numpy(dtype=float)
    station_lon = stations["longitude"].to_numpy(dtype=float)
    ids, distances = [], []
    for latitude, longitude in zip(
        np.asarray(latitudes, dtype=float),
        np.asarray(longitudes, dtype=float), strict=True,
    ):
        separation = _great_circle_km(
            latitude, longitude, station_lat, station_lon,
        )
        pick = int(np.argmin(separation))
        ids.append(stations["station"].iloc[pick])
        distances.append(float(separation[pick]))
    return pd.DataFrame({"station": ids, "station_km": distances})


# ===========================================================================
# Pipeline adapter: irregular reports -> a regular panel axis
# ===========================================================================


def _vector_mean_direction(
    degrees: pd.Series, speeds: pd.Series,
) -> float:
    """Mean wind direction as a VECTOR mean, in degrees FROM.

    A scalar mean of directions is wrong at the wrap, and wrong in the
    worst way: 350 deg and 10 deg are ten degrees apart and average to
    **180 deg**, pointing the opposite way, with no error and a perfectly
    ordinary-looking value. So the reports are averaged as unit vectors.

    Calm and variable reports are excluded rather than averaged in. ASOS
    encodes both as ``drct=0``, which as a number is due north; a calm
    hour has no direction, and feeding it one would drag the mean toward
    north in exactly the light-wind conditions where the directional
    persistence term is least meaningful.
    """
    valid = degrees.notna() & speeds.notna() & (speeds > 0.0) & (degrees != 0.0)
    if not valid.any():
        return float("nan")
    radians = np.radians(degrees[valid].to_numpy(dtype=float))
    east = float(np.mean(np.sin(radians)))
    north = float(np.mean(np.cos(radians)))
    if np.hypot(east, north) < 1e-12:
        # Opposed reports in equal number: the resultant vector vanishes,
        # so there is no mean direction, and 0.0 would read as due north.
        #
        # Tested against the MAGNITUDE rather than against each component
        # being 0.0, because exact cancellation does not survive radians:
        # due east and due west give an east component of exactly 0.0 but a
        # north component of -6e-17, and ``arctan2(0.0, -6e-17)`` is 180
        # degrees - a confident due-south answer from two reports that are
        # east and west.
        return float("nan")
    return float(np.degrees(np.arctan2(east, north)) % 360.0)


def resample_regular(
    observations: pd.DataFrame,
    *,
    freq: str = "1h",
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Put irregular station reports on a regular time axis.

    The archive's cadence is irregular by design - a routine report near
    the top of each hour plus a SPECIAL whenever conditions change
    abruptly, so a gusty hour carries more rows than a calm one. Every
    rolling operator in the hazard pipelines counts ROWS, and
    :mod:`foundation.temporal.panels` groups cells by a shared time axis,
    so both need a fixed step.

    Each bin takes the **maximum** sustained speed and the **maximum**
    gust, not the mean. The peak is the point: a SPECIAL is issued because
    the wind changed, and averaging it against the routine report either
    side discards the very observation that made including SPECIALs worth
    +0.05 AUC. Direction is the vector mean, for the reasons in
    :func:`_vector_mean_direction`.

    Hours with no report at all are emitted as NaN rather than dropped or
    filled. Dropping them would leave a ragged axis that silently
    shortens every window; filling them would invent weather. NaN is what
    the pipelines' coverage flag and NaN-skipping windows are for.
    """
    if observations.empty:
        raise ValueError("no observations to resample")
    frame = observations.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["bin"] = frame["timestamp"].dt.floor(freq)

    # Aggregated with one grouped reduction rather than a Python loop over
    # groups. At validation scale that loop is ~790,000 iterations (45
    # stations x two years of hours) and dominates the run; the vectorized
    # form is checked against it for equality in the tests.
    #
    # The direction is handled by carrying the unit-vector COMPONENTS
    # through the groupby and taking arctan2 of their means afterwards,
    # which is the same vector mean as _vector_mean_direction and the only
    # way to express it as a mean. Calm and variable reports (drct == 0
    # with no wind) are excluded by being set NaN before the mean, since
    # ``mean`` skips NaN - rather than by filtering rows, which would also
    # remove them from the report count.
    degrees = frame.get("direction_deg")
    if degrees is None:
        degrees = pd.Series(np.nan, index=frame.index)
    usable = (
        degrees.notna() & frame["wind_mps"].notna()
        & (frame["wind_mps"] > 0.0) & (degrees != 0.0)
    )
    radians = np.radians(degrees.where(usable))
    frame["_east"] = np.sin(radians)
    frame["_north"] = np.cos(radians)

    grouped = frame.groupby(["station", "bin"], sort=True)
    summary = grouped.agg(
        wind_mps=("wind_mps", "max"),
        gust_mps=("gust_mps", "max"),
        _east=("_east", "mean"),
        _north=("_north", "mean"),
        reports=("wind_mps", "size"),
    ).reset_index().rename(columns={"bin": "timestamp"})
    resultant = np.hypot(summary["_east"], summary["_north"])
    summary["direction_deg"] = np.where(
        resultant < 1e-12,
        np.nan,
        np.degrees(np.arctan2(summary["_east"], summary["_north"])) % 360.0,
    )
    summary = summary.drop(columns=["_east", "_north"])[
        ["station", "timestamp", "wind_mps", "gust_mps", "direction_deg",
         "reports"]
    ]

    # Reindex every station onto one complete axis, so all of them share it.
    first = pd.Timestamp(start) if start is not None else summary["timestamp"].min()
    last = pd.Timestamp(end) if end is not None else summary["timestamp"].max()
    axis = pd.date_range(first, last, freq=freq)
    stations = sorted(summary["station"].unique())
    full = pd.MultiIndex.from_product([stations, axis],
                                      names=["station", "timestamp"])
    summary = (
        summary.set_index(["station", "timestamp"])
        .reindex(full)
        .reset_index()
    )
    summary["reports"] = summary["reports"].fillna(0).astype(int)
    gaps = int((summary["reports"] == 0).sum())
    logger.info(
        "ASOS: %d station-%s bins over %d stations, %d (%.1f%%) with no report",
        len(summary), freq, len(stations), gaps, 100.0 * gaps / len(summary),
    )
    return summary


def wind_panel(
    observations: pd.DataFrame,
    grid: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    freq: str = "1h",
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    max_station_km: float | None = None,
) -> pd.DataFrame:
    """Observations as a wind frame the hazard pipelines can run on.

    Returns one row per cell per time step with the columns
    :meth:`WindHazardPipeline.run` reads - ``h3_index_res9``,
    ``timestamp``, ``wind_speed_mps``, ``wind_direction_deg`` and
    ``gust_speed_mps`` - plus ``station`` and ``station_km`` so the
    distance stays visible downstream.

    ``station_km`` is not a diagnostic to be glanced at. Each cell is
    assigned its NEAREST station's observations verbatim; over Oklahoma
    and Kansas counties that station is a median 19 km away and 44 km at
    the 90th percentile. That is sound for a synoptic wind field, which is
    coherent over hundreds of kilometres, and it is not a measurement of
    the cell. ``max_station_km`` drops cells beyond a distance rather than
    letting a far-away station stand in for one silently.

    The caller must set ``config.cadence.samples_per_day`` to match
    ``freq``; the pipeline checks and raises if it does not.
    """
    required = {"h3_index_res9", "centroid_lat", "centroid_lon"}
    if not required <= set(grid.columns):
        raise ValueError(f"grid needs {sorted(required)}")
    regular = resample_regular(observations, freq=freq, start=start, end=end)

    assignment = nearest_station(
        grid["centroid_lat"].to_numpy(dtype=float),
        grid["centroid_lon"].to_numpy(dtype=float),
        stations,
    )
    mapping = pd.concat(
        [grid[["h3_index_res9"]].reset_index(drop=True), assignment], axis=1,
    )
    if max_station_km is not None:
        far = mapping["station_km"] > max_station_km
        if far.any():
            logger.warning(
                "ASOS: dropping %d of %d cells with no station within %.0f km",
                int(far.sum()), len(mapping), max_station_km,
            )
        mapping = mapping[~far]
        if mapping.empty:
            raise RuntimeError(
                f"no cell has a station within {max_station_km:.0f} km; "
                "widen max_station_km or request more networks"
            )

    # Only stations that were actually observed can be assigned. A cell whose
    # nearest station is absent from the archive would otherwise merge to an
    # all-NaN series that looks like a quiet period.
    observed = set(regular["station"].unique())
    unobserved = sorted(set(mapping["station"]) - observed)
    if unobserved:
        raise RuntimeError(
            f"{len(mapping[mapping['station'].isin(unobserved)])} cells were "
            f"assigned station(s) {unobserved[:5]} that returned no "
            "observations. Fetch those stations, or restrict the station "
            "table to the ones fetched before assigning."
        )

    panel = mapping.merge(regular, on="station", how="left")
    panel = panel.rename(columns={
        "wind_mps": "wind_speed_mps",
        "gust_mps": "gust_speed_mps",
        "direction_deg": "wind_direction_deg",
    })
    panel = panel.sort_values(["h3_index_res9", "timestamp"]).reset_index(
        drop=True,
    )
    logger.info(
        "ASOS: wind panel of %d rows, %d cells x %d steps at %s; "
        "station distance median %.1f km, p90 %.1f km",
        len(panel), panel["h3_index_res9"].nunique(),
        panel["timestamp"].nunique(), freq,
        float(mapping["station_km"].median()),
        float(mapping["station_km"].quantile(0.9)),
    )
    return panel
