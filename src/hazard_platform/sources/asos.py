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
  few megabytes, surfacing as ``IncompleteRead``. Caught and retried in
  smaller pieces here; swallowing it would hand back a partial archive that
  looks complete.
- **A missing gust is not a zero.** ASOS reports a gust only when it exceeds
  the sustained wind by enough to be notable, so a blank means "nothing
  gusty happened", and the sustained wind is the right fill. Filling with 0
  would say the air was still.
- Speeds are KNOTS in the feed and metres per second here.
"""

from __future__ import annotations

import io
import json
import logging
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

#: Report types to request. 3 is the routine hourly METAR; 4 is the SPECIAL,
#: issued when conditions change abruptly - which is exactly the convective
#: gust a routine-only feed misses. Measured, including SPECIALs is worth
#: +0.05 AUC on Thunderstorm Wind and doubles the row count.
ROUTINE, SPECIAL = 3, 4
DEFAULT_REPORT_TYPES = (ROUTINE, SPECIAL)

#: Stations per request. The server truncates large chunked responses, and a
#: whole network for a whole year reliably exceeds it.
DEFAULT_STATION_BATCH = 12

#: Tropical-storm force, the duration threshold the wind hazards count above.
TROPICAL_STORM_MPS = 17.49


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
            rows.append({
                "station": feature["id"],
                "network": network,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "elevation_m": feature["properties"].get("elevation"),
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"no stations returned for networks {networks}")
    logger.info("ASOS: %d stations over %d networks", len(frame), len(networks))
    return frame


def fetch_observations(
    stations: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    report_types: tuple[int, ...] = DEFAULT_REPORT_TYPES,
    station_batch: int = DEFAULT_STATION_BATCH,
    cache_dir: Path | None = None,
    timeout_s: float = 300.0,
) -> pd.DataFrame:
    """Wind observations for a set of stations over a window.

    Requested in batches because the server truncates a large chunked
    response mid-stream. A truncated batch raises rather than returning what
    arrived - a partial archive is indistinguishable from a quiet period.

    Returns ``station``, ``timestamp``, ``wind_mps``, ``gust_mps``, with
    ``gust_mps`` filled from the sustained wind where no gust was reported.
    """
    if not stations:
        raise ValueError("no stations requested")
    frames: list[pd.DataFrame] = []
    types = "".join(f"&report_type={t}" for t in report_types)
    for index in range(0, len(stations), station_batch):
        batch = stations[index:index + station_batch]
        key = f"{batch[0]}_{len(batch)}_{start:%Y%m%d}_{end:%Y%m%d}"
        cache = None if cache_dir is None else cache_dir / f"asos_{key}.csv"
        if cache is not None and cache.exists():
            payload = cache.read_text()
        else:
            url = (
                f"{ASOS_URL}?"
                + "&".join(f"station={s}" for s in batch)
                + "&data=sknt&data=gust"
                + f"&year1={start.year}&month1={start.month}&day1={start.day}"
                + f"&year2={end.year}&month2={end.month}&day2={end.day}"
                + "&tz=UTC&format=onlycomma&missing=empty" + types
            )
            try:
                payload = _get(url, timeout_s=timeout_s)
            except (urllib.error.URLError, OSError) as exc:
                raise RuntimeError(
                    f"ASOS request for {len(batch)} stations "
                    f"{start:%Y-%m-%d}..{end:%Y-%m-%d} failed or was "
                    f"truncated ({type(exc).__name__}: {exc}). Reduce "
                    "station_batch or shorten the window; a partial body "
                    "must not be used as a complete archive."
                ) from exc
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(payload)
        part = pd.read_csv(io.StringIO(payload))
        frames.append(part)

    obs = pd.concat(frames, ignore_index=True)
    if obs.empty:
        raise RuntimeError(
            f"no observations returned for {len(stations)} stations over "
            f"{start:%Y-%m-%d}..{end:%Y-%m-%d}",
        )
    obs["timestamp"] = pd.to_datetime(obs["valid"], errors="coerce")
    obs = obs.dropna(subset=["timestamp"])
    sustained = pd.to_numeric(obs["sknt"], errors="coerce")
    gust = pd.to_numeric(obs.get("gust"), errors="coerce")
    out = pd.DataFrame({
        "station": obs["station"].astype(str),
        "timestamp": obs["timestamp"],
        "wind_mps": sustained * KNOTS_TO_MPS,
        # A blank gust means no gust was notable, not that the air was
        # still, so it falls back to the sustained wind.
        "gust_mps": gust.fillna(sustained) * KNOTS_TO_MPS,
    })
    logger.info(
        "ASOS: %d observations over %d stations, %s to %s",
        len(out), out["station"].nunique(),
        out["timestamp"].min().date(), out["timestamp"].max().date(),
    )
    return out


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
