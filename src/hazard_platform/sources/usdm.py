"""US Drought Monitor county statistics: the ground truth for drought validation.

Source: the National Drought Mitigation Center's data service
(https://usdmdataservices.unl.edu). The USDM is a weekly, human-adjudicated
categorical assessment - D0 (abnormally dry) through D4 (exceptional drought) -
published every Thursday for the whole US. It is the closest thing to a labelled
dataset this platform has for any hazard, which is why drought is the first
model validated: twenty-plus years of weekly labels, free, at county
granularity, with no rare-event problem at the D0-D2 levels.

Two properties of the response that matter, both verified by
:func:`assert_cumulative`:

**The percentages are CUMULATIVE, not exclusive.** ``d2`` is the share of county
area in D2 *or worse*, so ``d0 >= d1 >= d2 >= d3 >= d4`` and ``none + d0 == 100``
always. Reading them as exclusive bands would understate severe drought badly -
in Providence County in September 2020, ``d2`` reads 100 while the exclusive D2
band was 47. The service exposes an exclusive form under a different
``statisticsType``; this reader pins the cumulative one and checks it.

**The area of interest is a state ABBREVIATION.** ``aoi=RI`` returns all five
Rhode Island counties; ``aoi=44``, the state FIPS, returns an empty list with
HTTP 200 rather than an error. An empty result is therefore ambiguous between
"no data" and "malformed request", which is why :func:`fetch_state` treats
zero rows as a failure unless the caller opts out.

What the USDM is not
--------------------
It is an expert synthesis of many indicators, not an instrument reading. Its
authors use precipitation, soil moisture, streamflow, vegetation health and
local reports. So agreeing with the USDM means agreeing with skilled human
judgement informed by inputs this platform does not read - a meaningful test,
but not a measurement of physical truth. It is also **persistent by
construction**: categories are revised weekly from the prior week's map, so
predicting "same as last week" scores well on presence and tells you nothing.
Validate onset, not presence; see :func:`onset_labels`.
"""

from __future__ import annotations

import datetime
import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

USDM_URL = (
    "https://usdmdataservices.unl.edu/api/CountyStatistics/"
    "GetDroughtSeverityStatisticsByAreaPercent"
)

#: ``statisticsType=1`` is the cumulative form (``d2`` = D2 or worse).
STATISTICS_TYPE_CUMULATIVE = "1"

#: Drought categories, weakest to strongest.
CATEGORIES = ("d0", "d1", "d2", "d3", "d4")

#: The cumulative invariant is checked to this tolerance; the service returns
#: percentages rounded to two decimals, which can leave a small residue.
CUMULATIVE_TOLERANCE = 0.05

#: PREVALENCE, not magnitude, separates a bad record from a changed encoding.
#:
#: The published archive contains individual corrupt rows. The 2018-06-05 map
#: week has two, in adjacent Oklahoma-panhandle counties: Baca County, Colorado
#: reports d2 = 100.00 against d1 = 99.49 (off by 0.5), and Cimarron County,
#: Oklahoma reports d2 = 100.00 against d0 = 37.37 (off by 62.6). Magnitude was
#: the first discriminator tried and it misfires on exactly this: the Cimarron
#: row is wildly wrong yet is still 1 row in 44,275, obviously a bad record
#: rather than a re-encoded feed. A genuine switch to exclusive bands would
#: breach the ordering on essentially EVERY row, which is what this catches.
#: The magnitude is still reported, so a large repair is conspicuous.
MAX_VIOLATION_FRACTION = 0.01


def _as_api_date(value: datetime.date) -> str:
    """The service wants ``M/D/YYYY``, not ISO."""
    return f"{value.month}/{value.day}/{value.year}"


class _IsolatedInconsistency(RuntimeError):
    """A handful of bad archive rows, as opposed to a changed encoding."""


def repair_cumulative(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Force the category columns to be non-increasing, returning the fix count.

    Only ever applied after :func:`assert_cumulative` has established that the
    breach is isolated and small. The repair walks from the strongest category
    down, raising each weaker one to at least its stronger neighbour: if
    ``d2 = 100`` then ``d1`` cannot be 99.49, because the area in D2-or-worse is
    part of the area in D1-or-worse.
    """
    out = frame.copy()
    fixed = 0
    for weaker, stronger in zip(
        reversed(CATEGORIES[:-1]), reversed(CATEGORIES[1:]), strict=True,
    ):
        needs = out[stronger] > out[weaker]
        fixed += int(needs.sum())
        out.loc[needs, weaker] = out.loc[needs, stronger]
    # Raising d0 breaks the coverage invariant unless `none` follows it down:
    # `none` is by definition the area NOT in D0-or-worse, so repairing one
    # without the other trades a cumulative violation for a coverage violation.
    stale = (out["none"] + out["d0"] - 100.0).abs() > CUMULATIVE_TOLERANCE
    fixed += int(stale.sum())
    out.loc[stale, "none"] = 100.0 - out.loc[stale, "d0"]
    return out, fixed


def assert_cumulative(frame: pd.DataFrame) -> None:
    """Raise unless the category columns are cumulative and complete.

    Guards the assumption the whole validation rests on. If the service ever
    switches to exclusive bands, every severity threshold downstream silently
    becomes a different question, and the numbers would still look plausible.

    Distinguishes two failures that a single tolerance cannot. An ISOLATED,
    SMALL breach is a bad record in the published archive and raises here only
    so :func:`repair_cumulative` can log and fix it. A LARGE or WIDESPREAD
    breach means the encoding changed, which no repair should paper over.
    """
    if frame.empty:
        return
    for stronger, weaker in zip(CATEGORIES[1:], CATEGORIES[:-1], strict=True):
        excess = frame[stronger] - frame[weaker]
        violations = excess > CUMULATIVE_TOLERANCE
        if not violations.any():
            continue
        worst = float(excess[violations].max())
        fraction = float(violations.mean())
        if fraction > MAX_VIOLATION_FRACTION:
            raise RuntimeError(
                f"USDM {stronger} exceeds {weaker} in {int(violations.sum())} of "
                f"{len(frame)} rows ({fraction:.2%}), by up to {worst:.2f} points; "
                "that is too widespread to be bad records, so the response is "
                "not cumulative and every severity threshold downstream means "
                "something different than intended",
            )
        dates = ""
        if "map_date" in frame.columns:
            affected = sorted({str(d)[:10] for d in frame.loc[violations, "map_date"]})
            dates = f" on {', '.join(affected[:4])}"
        raise _IsolatedInconsistency(
            f"{stronger} exceeds {weaker} in {int(violations.sum())} of "
            f"{len(frame)} rows, by up to {worst:.2f} points{dates}",
        )
    total = frame["none"] + frame["d0"]
    bad = frame[(total - 100.0).abs() > CUMULATIVE_TOLERANCE]
    if not bad.empty:
        raise RuntimeError(
            f"USDM none+d0 is not 100 in {len(bad)} row(s) "
            f"(range {total.min():.2f}..{total.max():.2f}); the area percentages "
            "do not cover the county",
        )


def fetch_state(
    state_code: str,
    start: datetime.date,
    end: datetime.date,
    *,
    cache_path: Path | None = None,
    url: str = USDM_URL,
    timeout_s: float = 180.0,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Weekly county drought statistics for one state.

    ``state_code`` is a two-letter abbreviation. Returns one row per county per
    USDM week with the cumulative category percentages, a ``map_date`` and the
    validity window.
    """
    if cache_path is not None and cache_path.exists():
        payload = json.loads(cache_path.read_text())
    else:
        params = {
            "aoi": state_code.upper(),
            "startdate": _as_api_date(start),
            "enddate": _as_api_date(end),
            "statisticsType": STATISTICS_TYPE_CUMULATIVE,
        }
        request = urllib.request.Request(
            f"{url}?{urllib.parse.urlencode(params)}",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"USDM did not return JSON for {state_code}: {raw[:300]!r}",
            ) from exc
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload))

    if not payload and not allow_empty:
        raise RuntimeError(
            f"USDM returned no rows for {state_code} {start}..{end}. The service "
            "answers a bad area-of-interest with an empty list and HTTP 200, so "
            "this is as likely a malformed request as a genuine gap - note that "
            "the aoi must be a state ABBREVIATION, not a FIPS code",
        )
    frame = pd.DataFrame(payload)
    if frame.empty:
        return frame
    frame = frame.rename(columns={"mapDate": "map_date", "validStart": "valid_start",
                                  "validEnd": "valid_end"})
    for column in ("map_date", "valid_start", "valid_end"):
        frame[column] = pd.to_datetime(frame[column])
    for column in ("none", *CATEGORIES):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["fips"] = frame["fips"].astype(str).str.zfill(5)
    try:
        assert_cumulative(frame)
    except _IsolatedInconsistency as exc:
        frame, fixed = repair_cumulative(frame)
        logger.warning(
            "USDM %s %s..%s: %s; repaired %d value(s) by enforcing the "
            "cumulative ordering", state_code, start, end, exc, fixed,
        )
        assert_cumulative(frame)
    return frame.sort_values(["fips", "map_date"]).reset_index(drop=True)


def fetch_states(
    state_codes: list[str],
    start: datetime.date,
    end: datetime.date,
    *,
    cache_dir: Path | None = None,
    url: str = USDM_URL,
) -> pd.DataFrame:
    """:func:`fetch_state` over several states, cached one file per state-range."""
    frames = []
    for code in state_codes:
        cache_path = None
        if cache_dir is not None:
            cache_path = cache_dir / f"usdm_{code.lower()}_{start:%Y%m%d}_{end:%Y%m%d}.json"
        frames.append(fetch_state(code, start, end, cache_path=cache_path, url=url))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def severity_labels(
    frame: pd.DataFrame, *, level: str = "d2", coverage_pct: float = 50.0,
) -> pd.DataFrame:
    """Binary "in drought at ``level`` or worse" per county-week.

    ``coverage_pct`` is how much of the county must be at that level for the
    week to count. 50 is a deliberate choice: a county with 5 % of its area in
    D2 is not meaningfully in D2, and a threshold of 0 would label almost every
    week in a dry year.
    """
    if level not in CATEGORIES:
        raise ValueError(f"level must be one of {CATEGORIES}, got {level!r}")
    out = frame[["fips", "county", "state", "map_date", level]].copy()
    out["in_drought"] = out[level] >= coverage_pct
    return out.rename(columns={level: "coverage_pct_at_level"})


def onset_labels(
    frame: pd.DataFrame, *, level: str = "d2", coverage_pct: float = 50.0,
) -> pd.DataFrame:
    """Weeks where a county CROSSES INTO ``level`` or worse.

    This is the task worth scoring. The USDM is revised from the previous
    week's map, so drought presence is strongly autocorrelated and "same as
    last week" is a near-unbeatable predictor of presence while carrying no
    information about the physics. Onset removes that: the sample is restricted
    to county-weeks that were NOT in drought the week before, and the label is
    whether drought began.

    ``eligible`` marks the rows that belong in the sample - the first week of
    each county's series has no predecessor and is excluded.
    """
    labelled = severity_labels(frame, level=level, coverage_pct=coverage_pct)
    labelled = labelled.sort_values(["fips", "map_date"]).reset_index(drop=True)
    previous = labelled.groupby("fips")["in_drought"].shift(1)
    labelled["was_in_drought"] = previous
    labelled["eligible"] = previous.notna() & (~previous.fillna(False).astype(bool))
    labelled["onset"] = labelled["eligible"] & labelled["in_drought"]
    return labelled
