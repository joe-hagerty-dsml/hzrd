"""USGS NWIS daily streamflow, as an observed target for the flood model.

Streamflow is a different class of evidence from the event catalogues the other
harnesses use. NOAA Storm Events records a *human report* that a flood
happened, with all the reporting bias that carries: populated counties generate
more reports than empty ones for the same rainfall. A stream gauge measures the
basin's actual hydrologic response every day, whether anyone was there to see
it or not.

Three design decisions matter more than the plumbing:

**The target is each gauge's OWN high-flow exceedance, not a flow threshold.**
A large river at low water carries more cubic feet per second than a creek in
spate, so any absolute threshold would simply rank gauges by drainage area.
Comparing each gauge against its own distribution removes basin size from the
question. See :func:`high_flow_labels`.

**Small basins only, by default.** A large basin integrates rainfall over days
and routes it slowly, so its peak lags the weather that caused it by longer
than a daily model can express; large rivers are also the regulated ones, where
a dam operator rather than the rainfall sets today's discharge. Restricting to
small drainage areas keeps the rainfall-runoff relation tight enough that a
same-day comparison means something. It also discards the biggest rivers, which
is a real limit on what this validates.

**Discharge is reported with a qualification code and some of it is estimated.**
Provisional and ice-affected values are kept or dropped explicitly rather than
silently averaged in - winter ice affects the rating curve, which is exactly
the season a freeze-driven hazard would be scored in.
"""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DAILY_VALUES_URL = "https://waterservices.usgs.gov/nwis/dv/"
SITE_URL = "https://waterservices.usgs.gov/nwis/site/"

#: Discharge, cubic feet per second.
DISCHARGE_PARAMETER = "00060"

#: Stream sites only - not springs, canals or wells.
STREAM_SITE_TYPE = "ST"

#: Default upper bound on drainage area, square miles. Chosen so the basin's
#: response to rainfall lands within a day rather than being routed across
#: several, and to exclude the large regulated rivers.
DEFAULT_MAX_DRAIN_AREA_SQMI = 500.0

#: Quantile defining a high-flow day WITHIN one gauge's own record.
DEFAULT_HIGH_FLOW_QUANTILE = 0.95

#: NWIS qualification codes that mean the value is not a clean measurement.
#: ``Ice`` is the one that matters: winter ice disturbs the rating curve, and
#: winter is when a freeze-driven hazard would be scored.
SUSPECT_QUALIFIERS = ("Ice", "Eqp", "Mnt", "Dis", "Bkw", "Ssn", "Rat", "***")


@dataclass(frozen=True)
class Gauge:
    """One stream gauge with a location and a drainage area."""

    site_no: str
    name: str
    lat: float
    lon: float
    drain_area_sqmi: float
    state: str


def _read_rdb(payload: bytes) -> pd.DataFrame:
    """Parse USGS RDB: tab-separated, ``#`` comments, a format line after the header.

    The format line (``5s 15s 50s ...``) sits between the header and the data
    and is not data. Reading it as a row is the classic RDB mistake - it makes
    every column a string and silently prepends a junk record.
    """
    text = payload.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    if len(lines) < 2:
        return pd.DataFrame()
    header = lines[0].split("\t")
    body = [ln.split("\t") for ln in lines[2:] if ln.strip()]
    if not body:
        return pd.DataFrame(columns=header)
    width = len(header)
    rows = [r[:width] + [""] * (width - len(r)) for r in body]
    return pd.DataFrame(rows, columns=header)


#: HTTP statuses worth retrying. NWIS answers 503 under load rather than
#: queueing, and a state-wide daily-values request for a few hundred gauges is
#: exactly the shape of request that triggers it - so a single 503 must not end
#: a run that has already spent minutes on the states before it.
RETRY_STATUSES = (429, 500, 502, 503, 504)

#: Attempts per request, and the base of the exponential backoff in seconds.
MAX_ATTEMPTS = 5
BACKOFF_BASE_S = 2.0


def _fetch(
    url: str, params: dict, cache: Path | None, timeout_s: float,
    *, max_attempts: int = MAX_ATTEMPTS,
) -> bytes:
    """A cached GET, retrying the statuses NWIS uses to shed load.

    Backoff is exponential and deliberately patient: NWIS is a public service
    being asked for a year of daily values across hundreds of gauges, and
    hammering it after a 503 is both rude and ineffective.
    """
    if cache is not None and cache.exists():
        return cache.read_bytes()
    full = f"{url}?{urllib.parse.urlencode(params)}"
    last: Exception | None = None
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(full, timeout=timeout_s) as response:
                payload = response.read()
            break
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in RETRY_STATUSES:
                raise
        except urllib.error.URLError as exc:
            last = exc
        if attempt < max_attempts - 1:
            delay = BACKOFF_BASE_S * (2 ** attempt)
            logger.warning(
                "NWIS %s on attempt %d/%d; retrying in %.0fs",
                last, attempt + 1, max_attempts, delay,
            )
            time.sleep(delay)
    else:
        raise RuntimeError(
            f"NWIS did not answer after {max_attempts} attempts: {last}",
        ) from last
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(payload)
    return payload


def fetch_gauges(
    state: str,
    *,
    cache_dir: Path | None = None,
    max_drain_area_sqmi: float = DEFAULT_MAX_DRAIN_AREA_SQMI,
    timeout_s: float = 120.0,
) -> list[Gauge]:
    """Stream gauges in ``state`` with daily discharge and a known drainage area.

    Gauges with no reported drainage area are DROPPED rather than kept with an
    assumed one: the area is what decides whether the basin is small enough for
    a same-day comparison to be meaningful, so guessing it would quietly admit
    the large regulated rivers this filter exists to exclude.
    """
    cache = None if cache_dir is None else cache_dir / f"nwis_sites_{state.lower()}.rdb"
    payload = _fetch(
        SITE_URL,
        {
            "format": "rdb", "stateCd": state, "parameterCd": DISCHARGE_PARAMETER,
            "siteType": STREAM_SITE_TYPE, "siteStatus": "all",
            "hasDataTypeCd": "dv", "siteOutput": "expanded",
        },
        cache, timeout_s,
    )
    frame = _read_rdb(payload)
    if frame.empty:
        logger.warning("no NWIS sites for %s", state)
        return []

    area = pd.to_numeric(frame.get("drain_area_va"), errors="coerce")
    lat = pd.to_numeric(frame.get("dec_lat_va"), errors="coerce")
    lon = pd.to_numeric(frame.get("dec_long_va"), errors="coerce")
    keep = (
        area.notna() & (area > 0) & (area <= max_drain_area_sqmi)
        & lat.notna() & lon.notna()
    )
    gauges = [
        Gauge(
            site_no=str(frame["site_no"].iloc[i]).strip(),
            name=str(frame["station_nm"].iloc[i]).strip(),
            lat=float(lat.iloc[i]), lon=float(lon.iloc[i]),
            drain_area_sqmi=float(area.iloc[i]), state=state.upper(),
        )
        for i in np.flatnonzero(keep.to_numpy())
    ]
    logger.info(
        "%s: %d gauges of %d within %.0f sq mi",
        state.upper(), len(gauges), len(frame), max_drain_area_sqmi,
    )
    return gauges


def fetch_daily_discharge(
    state: str,
    start: str,
    end: str,
    *,
    cache_dir: Path | None = None,
    drop_suspect: bool = True,
    timeout_s: float = 300.0,
) -> pd.DataFrame:
    """Daily mean discharge for every gauge in a state.

    Returns ``site_no``, ``date``, ``discharge_cfs`` and ``qualifier``.

    The value and qualifier columns are NOT fixed names: NWIS numbers them per
    time series, like ``12345_00060_00003`` and ``12345_00060_00003_cd``, so
    they are discovered by suffix rather than assumed.
    """
    cache = (
        None if cache_dir is None
        else cache_dir / f"nwis_dv_{state.lower()}_{start}_{end}.rdb"
    )
    payload = _fetch(
        DAILY_VALUES_URL,
        {
            "format": "rdb", "stateCd": state, "startDT": start, "endDT": end,
            "parameterCd": DISCHARGE_PARAMETER, "siteStatus": "all",
            "statCd": "00003",  # daily MEAN
        },
        cache, timeout_s,
    )
    frame = _read_rdb(payload)
    if frame.empty or "site_no" not in frame.columns:
        logger.warning("no NWIS daily values for %s", state)
        return pd.DataFrame(
            columns=["site_no", "date", "discharge_cfs", "qualifier"],
        )

    # One mean-discharge column and its qualifier, whatever they are numbered.
    value_cols = [
        c for c in frame.columns
        if c.endswith("_00060_00003") and not c.endswith("_cd")
    ]
    if not value_cols:
        logger.warning("no 00060 mean column for %s: %s", state, list(frame.columns))
        return pd.DataFrame(
            columns=["site_no", "date", "discharge_cfs", "qualifier"],
        )

    parts = []
    for column in value_cols:
        qualifier_col = f"{column}_cd"
        part = pd.DataFrame({
            "site_no": frame["site_no"].astype(str).str.strip(),
            "date": pd.to_datetime(frame["datetime"], errors="coerce"),
            "discharge_cfs": pd.to_numeric(frame[column], errors="coerce"),
            "qualifier": (
                frame[qualifier_col].astype(str).str.strip()
                if qualifier_col in frame.columns else ""
            ),
        })
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out = out[out["date"].notna() & out["discharge_cfs"].notna()]

    if drop_suspect:
        before = len(out)
        bad = out["qualifier"].apply(
            lambda q: any(code in q for code in SUSPECT_QUALIFIERS),
        )
        out = out[~bad]
        if before - len(out):
            logger.info(
                "%s: dropped %d of %d suspect daily values (ice, equipment, "
                "estimated rating)", state.upper(), before - len(out), before,
            )
    return out.drop_duplicates(["site_no", "date"]).reset_index(drop=True)


def high_flow_labels(
    discharge: pd.DataFrame,
    *,
    quantile: float = DEFAULT_HIGH_FLOW_QUANTILE,
    min_days: int = 180,
) -> pd.DataFrame:
    """Flag each gauge-day that exceeds THAT GAUGE's own high-flow quantile.

    Per-gauge rather than pooled, which is the whole point: a 95th-percentile
    day on a creek and on a river are both "this basin is running high", while
    a single pooled threshold in cubic feet per second would just select the
    large basins and call them floods every day.

    Gauges with fewer than ``min_days`` of record are dropped - a quantile over
    a short record is not a climatology, and a gauge with 20 days of data would
    contribute a threshold set by whatever weather happened to fall in them.
    """
    if discharge.empty:
        return discharge.assign(high_flow=pd.Series(dtype=bool), threshold_cfs=np.nan)
    counts = discharge.groupby("site_no")["discharge_cfs"].transform("size")
    usable = discharge[counts >= min_days].copy()
    if usable.empty:
        logger.warning("no gauge has %d days of record", min_days)
        return usable.assign(high_flow=pd.Series(dtype=bool), threshold_cfs=np.nan)
    threshold = usable.groupby("site_no")["discharge_cfs"].transform(
        lambda s: s.quantile(quantile),
    )
    usable["threshold_cfs"] = threshold
    usable["high_flow"] = usable["discharge_cfs"] > threshold
    logger.info(
        "high flow: %d of %d gauge-days over the per-gauge q%.2f, %d gauges",
        int(usable["high_flow"].sum()), len(usable), quantile,
        usable["site_no"].nunique(),
    )
    return usable
