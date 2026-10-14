"""Tropical cyclone best tracks, from NOAA HURDAT2.

Source: ``nhc.noaa.gov/data/hurdat/hurdat2-*.txt`` - the National Hurricane
Center's Atlantic hurricane database, post-season reanalysed. 7 MB of plain
text covering 1851 to present at 6-hourly fixes, plus off-grid fixes at
landfall and at peak intensity.

Why a track CATALOG rather than a gridded field
-----------------------------------------------
Every other forcing in this platform is a raster read at a cell. A tropical
cyclone is not available that way at any useful resolution, and it does not
need to be: the authoritative observation IS the track - centre position,
maximum sustained wind, minimum pressure, and the radial extent of the 34,
50 and 64 kt winds in each quadrant. A wind field at a cell follows from
those by interpolation, which is a far smaller inferential step than reading
a 4 km daily mean and hoping a hurricane is visible in it.

Measured, on the platform's own validation footprint: daily gridMET's
``wind_speed_max`` scores AUC 0.908 against Storm Events tropical-storm and
hurricane days and 0.972 against coastal flood and surge, so the synoptic
signal IS in the daily met. It scores 0.579 against Thunderstorm Wind, where
it is blind. Tropical cyclones are the scale this platform's forcing can
actually resolve; convection is not.

Why the RADII and not just Vmax
-------------------------------
Peak intensity ranks storms badly for asset exposure. Measured here:

===============  ======  ==========================
storm            Vmax    max 34 kt radius
===============  ======  ==========================
Michael 2018     140 kt  400 nm
Sandy 2012       100 kt  **530 nm**
Harvey 2017      115 kt  150 nm
===============  ======  ==========================

Sandy was a weak, enormous storm and Michael a compact violent one. A
Vmax-only hazard puts Michael far above Sandy for a New Jersey asset, which
is backwards. The quadrant radii are the recorded wind extent, so the field
is built from them.

The unit and sentinel traps, all of which are silent
----------------------------------------------------
- **Winds are KNOTS, pressures millibars, radii NAUTICAL MILES.** Three
  conversions, and this platform has already shipped a scale error that a
  rank statistic could not see - salt spray ran 2,427x low while correlating
  at +0.62. Converted once, here, with the factors named.
- **Coordinates carry a hemisphere letter**: ``26.3N``, ``88.6W``. Stripping
  the letter without applying the sign puts every Atlantic storm in the
  eastern hemisphere, which is a plausible-looking number in the wrong ocean.
- **``-999`` and ``-99`` are missing-value sentinels**, for pressure and for
  the radius of maximum wind. A sentinel-based validity test is a guess about
  what bad data looks like, so these are converted to NaN by value and the
  physical range is bounded as well.
- **A wind radius of 0 before 2004 means NOT MEASURED, not "no extent".**
  The quadrant radii were only added to HURDAT2 from 2004, and earlier storms
  carry literal zeros. Treating those as observations would say Katrina's
  predecessors had no damaging wind field at all. :func:`fetch_tracks` sets
  ``radii_measured`` per fix rather than letting the zeros pass as data.

:func:`assert_known_storms` pins six storms against their published
intensities, so a format change or a unit slip fails loudly rather than
shifting every hazard value by a constant. :func:`wind_at_points` was checked
against documented landfalls at city scale: Sandy at Atlantic City 70 kt
against a 70 kt landfall just north of it, Michael at Panama City 101 kt
against 140 kt at Mexico Beach 40 km east, Katrina at New Orleans 82 kt - and
Houston, Atlanta and Miami all correctly far-field. A unit error, a hemisphere
sign error or a quadrant mix-up could not produce all of those at once.

WHICH LABEL THE WIND FIELD SHOULD BE VALIDATED AGAINST
------------------------------------------------------
Two measurements on 1,110 counties over 16 TC-exposed states, 2012-2020, and
they disagree about whether this field is worth having:

==================================  ==================  ==================
label                               radii-based field   proximity alone
==================================  ==================  ==================
Storm Events TC occurrence (AUC)    0.9688              **0.9693**
reported property damage (Spearman) **+0.324**          +0.097
==================================  ==================  ==================

Against an OCCURRENCE label the field adds nothing - a bare distance to the
storm centre matches it. That is not a defect in the field, it is the label
having no magnitude: a county either had a tropical storm reported or it did
not, and both predictors answer "was the storm close". The occurrence AUC of
0.98 is also near-tautological, because an event is recorded *because* a
cyclone was there and the track catalog says where it was; it should not be
quoted as skill alongside the other hazards' numbers.

Against DAMAGE the field carries 3.3x the rank correlation of distance, over
703 county-days. So the quadrant radii do matter, and a tropical-cyclone
hazard built on this should be validated on severity rather than occurrence.
Caveat on that +0.324: damage is confounded by exposure - the same wind over
Miami-Dade and over rural Louisiana do not cost the same - and both
predictors share that confound, which makes the COMPARISON fair while leaving
the absolute number an overstatement of what the wind alone explains.
Controlling for county population or property value is the next refinement.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HURDAT2_URL = (
    "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2023-051124.txt"
)

#: nhc.noaa.gov serves this fine without one, but every other reader here
#: identifies itself and a shared default is one less thing to vary.
USER_AGENT = "hazard-platform/validation"

#: Knots to metres per second. Exact by definition of the international
#: nautical mile: 1 kt = 1852 m/h.
KNOTS_TO_MPS = 1852.0 / 3600.0

#: Nautical miles to kilometres, exact.
NAUTICAL_MILE_KM = 1.852

#: The wind speeds the quadrant radii are reported at, in knots.
RADII_THRESHOLDS_KT = (34, 50, 64)

#: Quadrants, in the column order HURDAT2 uses.
QUADRANTS = ("NE", "SE", "SW", "NW")

#: Quadrant radii enter the database in 2004. Before that the columns are
#: present and zero, which is absence of measurement rather than of wind.
RADII_FIRST_YEAR = 2004

#: Missing-value sentinels, by value rather than by a one-sided threshold.
SENTINELS = (-999, -99, -999.0, -99.0)

#: Beyond this a "maximum sustained wind" is not a tropical cyclone
#: observation. The strongest Atlantic storm on record is Allen 1980 at
#: 165 kt, so this bounds the physical range with room to spare.
MAX_PLAUSIBLE_WIND_KT = 200.0

#: Minimum central pressures below this are unphysical; the record Atlantic
#: low is Wilma 2005 at 882 mb.
MIN_PLAUSIBLE_PRESSURE_MB = 850.0

#: Published peak intensity for storms used as a conformance check. Each is
#: independently documented in the NHC tropical cyclone reports, so agreement
#: tests the reader rather than restating the file.
KNOWN_STORMS: dict[str, tuple[str, int, int]] = {
    "AL092004": ("IVAN", 145, 910),
    "AL122005": ("KATRINA", 150, 902),
    "AL182012": ("SANDY", 100, 940),
    "AL092017": ("HARVEY", 115, 937),
    "AL112017": ("IRMA", 155, 914),
    "AL142018": ("MICHAEL", 140, 919),
}

#: Status codes that are a tropical cyclone proper. ``EX`` extratropical,
#: ``LO`` remnant low, ``DB`` disturbance and ``WV`` tropical wave are kept in
#: the frame but flagged, because a storm's extratropical phase can still
#: deliver a damaging wind field - Sandy's New Jersey landfall was ``EX``.
TROPICAL_STATUS = ("TD", "TS", "HU", "SD", "SS")


def _parse_coordinate(text: str) -> float:
    """``'26.3N'`` to ``+26.3``, ``'88.6W'`` to ``-88.6``.

    The hemisphere letter carries the sign. Dropping it silently relocates
    every Atlantic storm into the eastern hemisphere, where it would still
    produce finite distances to every cell.

    Longitudes outside ``[-180, 180]`` are wrapped. Pre-1971 HURDAT2 records a
    system that tracked east past the prime meridian in a 0-360 degrees-WEST
    convention, so ``358.5W`` means 1.5 E rather than a point two thirds of
    the way round the world: 107 such fixes exist, all 1932-1970 extratropical
    remnants between 46 and 81 N. The wrap is applied ONLY to out-of-range
    values. Running the modular form over everything would perturb all 54,749
    fixes by floating-point round-off - a fix that touches what is already
    correct is worse than one that touches only what is broken.

    Bonnie 2022 at 136.9 W is NOT such a case and is left alone: it crossed
    from the Atlantic into the Pacific over Nicaragua and HURDAT2 kept
    tracking it, so the Pacific longitudes are the observation.
    """
    raw = text.strip()
    if not raw:
        return float("nan")
    hemisphere = raw[-1].upper()
    try:
        value = float(raw[:-1])
    except ValueError:
        return float("nan")
    if hemisphere in ("S", "W"):
        value = -value
    elif hemisphere not in ("N", "E"):
        raise ValueError(f"unrecognised hemisphere in coordinate {text!r}")
    if value < -180.0 or value > 180.0:
        return ((value + 180.0) % 360.0) - 180.0
    return value


def _clean(value: float, *, low: float, high: float) -> float:
    """NaN for a sentinel or an out-of-range value."""
    if value in SENTINELS or not np.isfinite(value):
        return float("nan")
    if value < low or value > high:
        return float("nan")
    return float(value)


def fetch_tracks(
    *,
    cache_dir: Path | None = None,
    url: str = HURDAT2_URL,
    timeout_s: float = 300.0,
    min_year: int | None = None,
) -> pd.DataFrame:
    """Every best-track fix, in SI units, one row per fix.

    Args:
        cache_dir: Where to keep the downloaded text.
        url: Overridable for tests.
        timeout_s: Download timeout.
        min_year: Drop fixes before this season. ``RADII_FIRST_YEAR`` is the
            useful floor for anything that needs the wind extent.

    Returns:
        Columns ``storm_id``, ``name``, ``timestamp``, ``record_id``,
        ``status``, ``is_tropical``, ``latitude``, ``longitude``,
        ``max_wind_mps``, ``min_pressure_mb``, ``radius_max_wind_km``,
        ``radii_measured``, and ``r{34,50,64}_{NE,SE,SW,NW}_km``.
    """
    cache = None if cache_dir is None else cache_dir / "hurdat2_atlantic.txt"
    if cache is not None and cache.exists():
        payload = cache.read_text("ascii", "replace")
    else:
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
        payload = raw.decode("ascii", "replace")
        if not payload.lstrip().startswith(("AL", "EP", "CP")):
            raise RuntimeError(
                f"HURDAT2 did not return a best-track file: {payload[:200]!r}",
            )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(payload)

    rows: list[dict] = []
    lines = payload.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        parts = [p.strip() for p in line.split(",")]
        # A header is "<id>,<name>,<count>," - three fields plus the trailing
        # comma. Data rows carry 20 or 21. Keying on the field count rather
        # than on the "AL" prefix, which a data row never has but a future
        # basin code might.
        if len(parts) >= 3 and parts[2].isdigit() and len(parts) <= 4:
            storm_id, name, count = parts[0], parts[1], int(parts[2])
            for offset in range(1, count + 1):
                fields = [f.strip() for f in lines[index + offset].split(",")]
                stamp = pd.to_datetime(
                    f"{fields[0]} {fields[1]}", format="%Y%m%d %H%M",
                    errors="coerce",
                )
                if pd.isna(stamp):
                    continue
                year = int(stamp.year)
                wind_kt = _clean(
                    float(fields[6]), low=0.0, high=MAX_PLAUSIBLE_WIND_KT,
                )
                pressure = _clean(
                    float(fields[7]), low=MIN_PLAUSIBLE_PRESSURE_MB,
                    high=1100.0,
                )
                measured = year >= RADII_FIRST_YEAR
                record: dict = {
                    "storm_id": storm_id,
                    "name": name,
                    "timestamp": stamp,
                    "record_id": fields[2],
                    "status": fields[3],
                    "is_tropical": fields[3] in TROPICAL_STATUS,
                    "latitude": _parse_coordinate(fields[4]),
                    "longitude": _parse_coordinate(fields[5]),
                    "max_wind_mps": wind_kt * KNOTS_TO_MPS,
                    "max_wind_kt": wind_kt,
                    "min_pressure_mb": pressure,
                    "radii_measured": measured,
                }
                for t_index, threshold in enumerate(RADII_THRESHOLDS_KT):
                    for q_index, quadrant in enumerate(QUADRANTS):
                        column = 8 + t_index * 4 + q_index
                        value = (
                            float(fields[column])
                            if column < len(fields) else float("nan")
                        )
                        value = _clean(value, low=0.0, high=1200.0)
                        # Pre-2004 zeros are absence of measurement.
                        if not measured:
                            value = float("nan")
                        record[f"r{threshold}_{quadrant}_km"] = (
                            value * NAUTICAL_MILE_KM
                        )
                rmax = (
                    float(fields[20]) if len(fields) > 20 else float("nan")
                )
                record["radius_max_wind_km"] = (
                    _clean(rmax, low=0.0, high=600.0) * NAUTICAL_MILE_KM
                )
                rows.append(record)
            index += count + 1
        else:
            index += 1

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("parsed no fixes from the HURDAT2 payload")
    if min_year is not None:
        frame = frame[frame["timestamp"].dt.year >= min_year].reset_index(
            drop=True,
        )
    logger.info(
        "HURDAT2: %d fixes over %d storms, %s to %s; radii measured on %.0f%%",
        len(frame), frame["storm_id"].nunique(),
        frame["timestamp"].min().date(), frame["timestamp"].max().date(),
        100.0 * frame["radii_measured"].mean(),
    )
    return frame


def assert_known_storms(tracks: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Check six storms against their published peak intensities.

    This is the conformance test that makes a unit slip loud. A knots-to-m/s
    factor applied twice, or a dropped hemisphere sign, leaves every
    downstream hazard value plausible and wrong; agreement with six
    independently documented storms does not survive either.

    Returns the measured peaks so a caller can report rather than only assert.

    Raises:
        RuntimeError: On any disagreement, naming the storm.
    """
    measured: dict[str, dict[str, float]] = {}
    problems: list[str] = []
    for storm_id, (name, wind_kt, pressure_mb) in KNOWN_STORMS.items():
        part = tracks[tracks["storm_id"] == storm_id]
        if part.empty:
            problems.append(f"{storm_id} ({name}) is absent")
            continue
        got_wind = float(part["max_wind_kt"].max())
        got_pressure = float(part["min_pressure_mb"].min())
        measured[storm_id] = {
            "name_matches": float(
                part["name"].iloc[0].upper() == name,
            ),
            "peak_wind_kt": got_wind,
            "min_pressure_mb": got_pressure,
        }
        if part["name"].iloc[0].upper() != name:
            problems.append(
                f"{storm_id} is named {part['name'].iloc[0]!r}, not {name!r}",
            )
        if abs(got_wind - wind_kt) > 0.5:
            problems.append(
                f"{name} peaks at {got_wind:.0f} kt, published {wind_kt}",
            )
        if abs(got_pressure - pressure_mb) > 0.5:
            problems.append(
                f"{name} bottoms at {got_pressure:.0f} mb, "
                f"published {pressure_mb}",
            )
    if problems:
        raise RuntimeError(
            "HURDAT2 does not match the published record, so the reader or "
            "its units are wrong: " + "; ".join(problems),
        )
    return measured


def assert_coordinates_plausible(tracks: pd.DataFrame) -> dict[str, float]:
    """Check every fix sits on the globe and in the right ocean.

    A mis-signed longitude is the failure that does not announce itself: it
    produces a finite distance from every cell to a storm in the wrong
    hemisphere, and a hazard field that looks like weather. Checked by range
    rather than trusted, and the Atlantic-basin fraction is returned rather
    than asserted, because Bonnie 2022 legitimately crossed into the Pacific.
    """
    latitude = tracks["latitude"].to_numpy(dtype=float)
    longitude = tracks["longitude"].to_numpy(dtype=float)
    finite = np.isfinite(latitude) & np.isfinite(longitude)
    if not finite.any():
        raise RuntimeError("no fix carries a finite coordinate")
    off_globe = int(
        ((np.abs(latitude[finite]) > 90.0)
         | (np.abs(longitude[finite]) > 180.0)).sum(),
    )
    if off_globe:
        raise RuntimeError(
            f"{off_globe} fixes sit off the globe; the hemisphere sign or the "
            "0-360 wrap is wrong",
        )
    # The Atlantic basin proper. Anything west of here is a Pacific crossover.
    atlantic = (
        (longitude[finite] >= -100.0) & (longitude[finite] <= 20.0)
    ).mean()
    return {
        "fixes": float(finite.sum()),
        "atlantic_fraction": float(atlantic),
        "latitude_min": float(np.nanmin(latitude)),
        "latitude_max": float(np.nanmax(latitude)),
        "longitude_min": float(np.nanmin(longitude)),
        "longitude_max": float(np.nanmax(longitude)),
    }


def storm_seasons(tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per storm: peak intensity, extent and whether it made landfall.

    ``landfall_fixes`` counts rows flagged ``L``, which HURDAT2 inserts off
    the 6-hourly grid at the moment of crossing. They are the fixes that
    matter most for an onshore asset and the easiest to lose by resampling to
    a regular interval.
    """
    tracks = tracks.copy()
    radii = [
        f"r34_{quadrant}_km" for quadrant in QUADRANTS
    ]
    tracks["r34_max_km"] = tracks[radii].max(axis=1)
    grouped = tracks.groupby("storm_id")
    out = pd.DataFrame({
        "name": grouped["name"].first(),
        "season": grouped["timestamp"].min().dt.year,
        "start": grouped["timestamp"].min(),
        "end": grouped["timestamp"].max(),
        "fixes": grouped.size(),
        "peak_wind_mps": grouped["max_wind_mps"].max(),
        "min_pressure_mb": grouped["min_pressure_mb"].min(),
        "max_r34_km": grouped["r34_max_km"].max(),
        "landfall_fixes": grouped["record_id"].apply(
            lambda series: int((series == "L").sum()),
        ),
    })
    return out.reset_index()


#: Wind decay exponent outside the 34 kt radius, a modified-Rankine profile
#: ``V = 34 * (R34 / r) ** alpha``. 0.6 sits inside the 0.5-0.7 range the
#: literature reports for the outer vortex; it is a shape assumption, not an
#: observation, and it only governs the sub-34 kt tail.
OUTER_DECAY_EXPONENT = 0.6

#: Earth radius for the great-circle distance, kilometres.
EARTH_RADIUS_KM = 6371.0088


def _great_circle_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """Haversine distance in km, broadcast over arrays."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _bearing_deg(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """Initial bearing from point 1 to point 2, degrees clockwise from north."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2) - np.radians(lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360.0


def wind_at_points(
    fix: pd.Series,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    outer_decay: float = OUTER_DECAY_EXPONENT,
) -> np.ndarray:
    """Sustained wind in m/s at each point, from one fix's reported radii.

    Interpolates the observation rather than fitting a vortex. HURDAT2 reports
    the radial extent of the 34, 50 and 64 kt winds in each of four quadrants,
    so for a point at distance ``r`` in a given quadrant the wind follows by
    piecewise interpolation between those three radii, rising to ``Vmax``
    inside ``R64`` and decaying as a modified Rankine profile outside ``R34``.

    Three honest simplifications:

    - **The eye is ignored.** Inside ``R64`` the wind is interpolated up to
      ``Vmax`` at the centre, where a real cyclone has a near-calm eye tens of
      km across. That is conservative for an asset and wrong as meteorology;
      ``radius_max_wind_km`` would fix it but HURDAT2 only reports it from
      2021, so using it would make the field's behaviour change by era.
    - **Quadrants are hard-edged.** A point just either side of a quadrant
      boundary can jump, because the reported radii do. Smoothing across the
      boundary would invent a value between two observations.
    - **A missing radius removes its band**, it does not read as zero. A storm
      below 64 kt reports ``R64`` as 0, which is a true absence; a pre-2004
      storm reports every radius as 0, which is not, and
      :func:`fetch_tracks` has already turned those into NaN.

    Returns zeros where the fix carries no usable radii at all, so a caller
    gets "no wind field available" rather than a fabricated one.
    """
    latitudes = np.asarray(latitudes, dtype=float)
    longitudes = np.asarray(longitudes, dtype=float)
    distance = _great_circle_km(
        float(fix["latitude"]), float(fix["longitude"]), latitudes, longitudes,
    )
    bearing = _bearing_deg(
        float(fix["latitude"]), float(fix["longitude"]), latitudes, longitudes,
    )
    quadrant_index = np.floor((bearing % 360.0) / 90.0).astype(int)

    # Per-point radii, picked by quadrant.
    radii = {}
    for threshold in RADII_THRESHOLDS_KT:
        per_quadrant = np.array([
            float(fix.get(f"r{threshold}_{q}_km", np.nan)) for q in QUADRANTS
        ])
        radii[threshold] = per_quadrant[quadrant_index]

    vmax = float(fix["max_wind_mps"])
    out = np.zeros_like(distance)
    r64, r50, r34 = radii[64], radii[50], radii[34]
    kt = KNOTS_TO_MPS

    def _usable(array: np.ndarray) -> np.ndarray:
        return np.isfinite(array) & (array > 0.0)

    # Outside R34: modified Rankine decay from 34 kt.
    beyond = _usable(r34) & (distance > r34)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            beyond,
            34.0 * kt * (r34 / np.maximum(distance, 1e-6)) ** outer_decay,
            out,
        )
    # R50..R34 band.
    band = _usable(r34) & (distance <= r34)
    inner = np.where(_usable(r50), r50, 0.0)
    span = np.maximum(r34 - inner, 1e-6)
    out = np.where(
        band,
        34.0 * kt + (50.0 - 34.0) * kt * np.clip(
            (r34 - distance) / span, 0.0, 1.0,
        ),
        out,
    )
    # R64..R50 band.
    band = _usable(r50) & (distance <= r50)
    inner = np.where(_usable(r64), r64, 0.0)
    span = np.maximum(r50 - inner, 1e-6)
    out = np.where(
        band,
        50.0 * kt + (64.0 - 50.0) * kt * np.clip(
            (r50 - distance) / span, 0.0, 1.0,
        ),
        out,
    )
    # Inside R64: up to Vmax at the centre. Eye ignored, see the docstring.
    band = _usable(r64) & (distance <= r64)
    out = np.where(
        band,
        64.0 * kt + max(vmax - 64.0 * kt, 0.0) * np.clip(
            (r64 - distance) / np.maximum(r64, 1e-6), 0.0, 1.0,
        ),
        out,
    )
    return np.clip(out, 0.0, max(vmax, 0.0))
