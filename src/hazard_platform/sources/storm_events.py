"""NOAA Storm Events: observed severe-weather occurrence, by place and date.

Source: NCEI's Storm Events Database, the National Weather Service's own record
of what happened - typed events with a date, a location and a narrative, 1950 to
present, free as annual CSVs. For hazards whose outcome is "a damaging storm
occurred", this is the closest public thing to ground truth.

Two traps, both guarded here, either of which silently produces a wrong join
-------------------------------------------------------------------------
**``CZ_FIPS`` is NOT a county FIPS when ``CZ_TYPE`` is 'Z'.** Events are coded
either by county ('C') or by NWS forecast ZONE ('Z'), and the ``CZ_FIPS`` column
carries a zone number in the second case. Every Ice Storm event is zone-coded -
all 327 of them in 2015 - so treating ``CZ_FIPS`` as a county FIPS does not fail
loudly, it joins ice storms onto whichever counties happen to share those
numbers. :func:`county_day_events` refuses to guess: it joins zone-coded rows on
``(state, CZ_NAME)`` against real county names and reports the match rate.

**The name match is partial and must be reported, not hidden.** About 83 % of
zone names are a county name in the same state; the rest are descriptive regions
("COASTAL PENDER", "CENTRAL LEA COUNTY", "CENTRAL COLUMBIA RIVER GORGE") that
cover part of a county or several. Those are dropped, which biases the label
toward zones that happen to be county-shaped - so a negative label means "no
ice storm was recorded for a zone we could match", not "no ice storm occurred".

The database is also a record of REPORTED events, so it carries reporting bias:
a storm over farmland with no damage may not appear, and reporting practice
varies by NWS office and has changed over time. It is an outcome record, not a
measurement.
"""

from __future__ import annotations

import gzip
import io
import logging
import re
import urllib.request
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

INDEX_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"

#: County-coded rows; zone-coded rows need the name join.
COUNTY_CODED = "C"
ZONE_CODED = "Z"

#: Suffixes the Census uses that NWS zone names omit.
_COUNTY_SUFFIX = re.compile(
    r"\s+(County|Parish|Borough|Census Area|Municipality|City and Borough|City)$",
    re.IGNORECASE,
)

STATE_NAME_TO_ABBR: dict[str, str] = {
    "ALABAMA": "AL", "ARIZONA": "AZ", "ARKANSAS": "AR", "CALIFORNIA": "CA",
    "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "DISTRICT OF COLUMBIA": "DC", "FLORIDA": "FL", "GEORGIA": "GA",
    "IDAHO": "ID", "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA",
    "KANSAS": "KS", "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME",
    "MARYLAND": "MD", "MASSACHUSETTS": "MA", "MICHIGAN": "MI",
    "MINNESOTA": "MN", "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT",
    "NEBRASKA": "NE", "NEVADA": "NV", "NEW HAMPSHIRE": "NH",
    "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH",
    "OKLAHOMA": "OK", "OREGON": "OR", "PENNSYLVANIA": "PA",
    "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD",
    "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT", "VERMONT": "VT",
    "VIRGINIA": "VA", "WASHINGTON": "WA", "WEST VIRGINIA": "WV",
    "WISCONSIN": "WI", "WYOMING": "WY",
}


def normalise_place(name: object) -> str:
    """Upper-case a county or zone name with the Census suffix removed."""
    if name is None or (isinstance(name, float) and name != name):
        return ""
    return _COUNTY_SUFFIX.sub("", str(name).strip()).strip().upper()


def _detail_filename(year: int, index_html: str) -> str:
    pattern = re.compile(
        rf"StormEvents_details-ftp_v1\.0_d{year}_c\d+\.csv\.gz",
    )
    names = sorted(set(pattern.findall(index_html)))
    if not names:
        raise RuntimeError(f"no Storm Events detail file listed for {year}")
    return names[-1]          # the most recent revision


def fetch_year(
    year: int, *, cache_dir: Path | None = None, index_url: str = INDEX_URL,
    timeout_s: float = 300.0,
) -> pd.DataFrame:
    """One year of Storm Events detail rows.

    The filenames carry a revision date that changes when NCEI reprocesses, so
    the directory index is read rather than the name being constructed.
    """
    cache = None if cache_dir is None else cache_dir / f"storm_events_{year}.csv.gz"
    if cache is not None and cache.exists():
        payload = cache.read_bytes()
    else:
        with urllib.request.urlopen(index_url, timeout=timeout_s) as response:
            index_html = response.read().decode("utf-8", "replace")
        name = _detail_filename(year, index_html)
        with urllib.request.urlopen(index_url + name, timeout=timeout_s) as response:
            payload = response.read()
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)
    with gzip.open(io.BytesIO(payload)) as handle:
        return pd.read_csv(handle, low_memory=False)


def county_day_events(
    detail: pd.DataFrame,
    event_types: tuple[str, ...],
    county_names: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Resolve typed events onto ``(fips, date)``, plus a coverage report.

    ``county_names`` needs ``fips``, ``state`` (two-letter) and ``name``.
    Returns the matched event-days and a dict describing how much was matched,
    because a silent partial join here would look like an absence of storms.
    """
    wanted = detail[detail["EVENT_TYPE"].isin(event_types)].copy()
    report = {"events": float(len(wanted))}
    if wanted.empty:
        return pd.DataFrame(columns=["fips", "date", "event_type"]), report

    wanted["abbr"] = wanted["STATE"].astype(str).str.upper().map(STATE_NAME_TO_ABBR)
    wanted["place"] = wanted["CZ_NAME"].map(normalise_place)
    report["zone_coded_fraction"] = float(
        (wanted["CZ_TYPE"] == ZONE_CODED).mean(),
    )

    lookup = county_names.copy()
    lookup["abbr"] = lookup["state"].astype(str).str.upper()
    lookup["place"] = lookup["name"].map(normalise_place)
    lookup = lookup.drop_duplicates(["abbr", "place"])[["abbr", "place", "fips"]]

    joined = wanted.merge(lookup, on=["abbr", "place"], how="left")
    report["name_match_fraction"] = float(joined["fips"].notna().mean())
    unmatched = sorted(joined.loc[joined["fips"].isna(), "CZ_NAME"].dropna().unique())
    report["unmatched_places"] = float(len(unmatched))
    if unmatched:
        logger.info(
            "Storm Events: %d of %d rows had no county-name match; examples: %s",
            int(joined["fips"].isna().sum()), len(joined), unmatched[:5],
        )

    resolved = joined[joined["fips"].notna()].copy()
    resolved["date"] = pd.to_datetime(
        resolved["BEGIN_YEARMONTH"].astype(int).astype(str)
        + resolved["BEGIN_DAY"].astype(int).astype(str).str.zfill(2),
        format="%Y%m%d", errors="coerce",
    )
    resolved = resolved[resolved["date"].notna()]
    out = (
        resolved[["fips", "date", "EVENT_TYPE"]]
        .rename(columns={"EVENT_TYPE": "event_type"})
        .drop_duplicates()
        .sort_values(["fips", "date"])
        .reset_index(drop=True)
    )
    report["event_days"] = float(len(out))
    return out, report
