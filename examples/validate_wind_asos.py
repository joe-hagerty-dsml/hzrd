r"""Does hourly ASOS wind make the WIND HAZARD better, not just the input?

The ASOS reader established that sub-hourly observation beats a daily mean
as a *predictor*: +0.12 AUC on Thunderstorm Wind, marginal on synoptic wind.
That measured a raw column, not the model. This measures the model, which is
a different and harder question - the composite has five terms and a
validation history of failing to beat its own best input.

Three arms, one footprint
-------------------------
Every arm runs the same :class:`WindHazardPipeline` over the same counties
and is scored on the same county-days, inner-joined, so the numbers compare:

    gridmet_daily   daily gridMET wind, gust SYNTHESIZED as 1.5 x V.
                    This is what ships.
    asos_daily      ASOS resampled to one record a day, taking the peak of
                    the sub-daily reports, with the OBSERVED gust.
    asos_hourly     ASOS at hourly cadence, observed gust, every temporal
                    term windowed over 168 records instead of 7.

The second and third arms separate two things the ASOS reader conflated. A
daily peak-of-hourly already carries most of the measured skill gain, and it
needs none of the sub-daily machinery - so if ``asos_hourly`` does not beat
``asos_daily``, the cadence work buys accuracy of DURATION rather than skill
at this label, and should be reported that way.

The bar
-------
As everywhere in this repo: the best single predictor available, not the
shipped index. That is what four composites have already failed against.
Here the hardest rival is the ASOS peak gust itself - the index's own main
input, measured.

What is NOT controlled
----------------------
Terrain support is left at defaults, so ``z0_m``, ``slope_deg`` and coastal
exposure are constant across counties and the exposure factor cannot
differentiate them. That weakens every arm EQUALLY and is therefore fair as
a comparison, while making any absolute number here a floor. It also means
this cannot test whether terrain helps; ``fit_terrain_v2.py`` already did
and rejected it.

Labels are reported damage, with every caveat
``validate_hazards_storm_events.py`` documents: sparse, office-dependent,
and biased down over empty land.

WHAT IT MEASURED
----------------
54,224 county-days over 50 counties and 39 stations, 2015-2017, every arm
on identical rows (1.1 % dropped where any predictor was missing).

The raw gain REPLICATES. On Thunderstorm Wind the ASOS peak gust scores
0.7380 against daily gridMET wind's 0.5938 - **+0.144 AUC**, confirming
the reader's +0.12 on an independent and 25x larger footprint.

The composite does NOT transmit it. Feeding the better input to the index
makes the index WORSE:

=============================  ==========  ============  ============
predictor                      synoptic    convective    five-term
=============================  ==========  ============  ============
raw ASOS peak sustained        **0.9058**  0.7149
raw gridMET wind_speed_max     0.8967      0.5938
raw ASOS peak gust             0.8766      0.7380
raw gridMET precipitation      0.5692      **0.9070**
INDEX gridmet_daily            0.8948      0.5936        0.8418/0.6019
INDEX asos_daily               0.8749      0.7373        0.7204/0.6291
INDEX asos_hourly              0.8763      0.7376        0.7307/0.5999
=============================  ==========  ============  ============

The INDEX rows are the ONE-TERM index that now ships. The last column is
what the five-term blend scored on these same rows, before
``measure_wind_term_subsets.py`` established that each of the four
non-pressure terms subtracts and they were dropped. Both are kept here
because the comparison is the finding.

Three things follow, and the third is the one that was being asked.

1. The index loses to a raw input on both labels - a fifth and sixth
   rejection for this composite, consistent with the four in
   ``fit_composite_weights.py``. That verdict stands after the drop: the
   one-term index reaches 0.8948 against ASOS peak sustained's 0.9058,
   which is close but still behind. What the drop changed is that the
   index stopped being WORSE than the input it is computed from.
   Per-term attribution is in ``wind.config.HazardIndexConfig``.
2. The ASOS arms lose MORE in the blend than the gridMET arm (0.146
   against 0.054), because the four non-pressure terms are all weaker on
   real station data than on an interpolated gridded product - gaps
   depress the accumulators, and observations are noisier than
   interpolation.
3. **Cadence itself buys nothing here**: hourly against daily is +0.0026
   on synoptic and -0.0326 on convective. The gain measured for ASOS is
   the OBSERVED GUST, which a daily peak-of-hourly already carries; it is
   not the sub-daily windowing. Note the duration term gets WORSE when
   measured properly (0.6566 hourly against 0.6341 daily on synoptic, and
   0.5244 against 0.5774 on convective) - reported damage tracks the peak,
   not how long the wind blew.

So the wiring is correct and the data is better, and the composite could
not use it - the pressure term carried the measured gust faithfully
(0.8763 against the raw gust's 0.8766) and the blend threw a seventh of an
AUC away. That blend is now gone, which is why the INDEX rows above equal
their own pressure term exactly: with one weighted term the index is a
monotone relabelling of it, and an identical AUC is the arithmetic rather
than a result.

And precipitation still beats every wind predictor on convective damage at
0.9070, which is the reader's spatial argument again: the nearest station
is a median 32.5 km from the county centroid here, and a downburst is one
to five kilometres across.

Usage::

    python examples/validate_wind_asos.py [--counties-per-state 12] \\
        [--scored-year 2017] [--networks OK_ASOS,KS_ASOS]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

import h3
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import footprint_terrain
from validate_drought_usdm import County, county_centroids
from validate_tropical_cyclone import spread_or_nan

from hazard_platform.hazards.wind.config import WindHazardModelConfig
from hazard_platform.hazards.wind.pipeline import WindHazardPipeline
from hazard_platform.sources import asos
from hazard_platform.sources import storm_events as SE
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.gridmet import GridMETReader
from hazard_platform.validation import metrics as M
from hazard_platform.validation import splits as S

logger = logging.getLogger("validate_wind_asos")

#: Set from --no-outlier-clip; read by :func:`arm` when it builds a config.
NO_OUTLIER_CLIP = False

CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"
ASOS_CACHE = CACHE / "asos"
OUTPUT = Path(__file__).parent / "demo_outputs" / "wind_asos_validation"

#: The hazard's stated target: synoptic windstorms, which a daily maximum
#: can already see. Thunderstorm Wind is scored SEPARATELY below rather
#: than pooled, because the two have opposite relationships to cadence and
#: pooling them would average the finding away.
SYNOPTIC = ("High Wind", "Strong Wind")
CONVECTIVE = ("Thunderstorm Wind",)

#: A day is above threshold if the index's own extreme t1 is crossed.
AGGREGATE = "max"

#: Everything scored, keyed by the label printed for it. Module-level
#: because the footprint is built by requiring every one of these to be
#: present on a row - see the dropna in :func:`main`.
PREDICTORS: dict[str, str] = {
    "INDEX gridmet_daily": "gridmet_daily__hazard_index",
    "INDEX asos_daily": "asos_daily__hazard_index",
    "INDEX asos_hourly": "asos_hourly__hazard_index",
    "raw gridMET wind_speed_max": "gridmet_wind_speed_max",
    "raw gridMET precipitation": "gridmet_precipitation",
    "raw ASOS peak gust": "asos_peak_gust",
    "raw ASOS peak sustained": "asos_peak_wind",
    "term asos_hourly exceedance_7d": "asos_hourly__exceedance_count_7d",
    "term asos_daily exceedance_7d": "asos_daily__exceedance_count_7d",
    "term asos_hourly pressure": "asos_hourly__dynamic_pressure_pa",
}


def select_counties(states: tuple[str, ...], per_state: int) -> list[County]:
    """Counties spread across each state by longitude."""
    frame = county_centroids()
    chosen: list[County] = []
    for state in states:
        pool = frame[frame["state"] == state].sort_values("lon").reset_index(
            drop=True,
        )
        if pool.empty:
            continue
        take = min(per_state, len(pool))
        picks = dict.fromkeys(
            np.linspace(0, len(pool) - 1, take).round().astype(int),
        )
        for i in picks:
            row = pool.loc[i]
            chosen.append(County(str(row.fips).zfill(5), row["name"], state,
                                 float(row.lat), float(row.lon)))
    return chosen


def support_frame(counties: list[County]) -> pd.DataFrame:
    """Per-county support, keyed on an H3 cell at the centroid.

    TERRAIN IS MEASURED, not defaulted. This docstring used to say
    "terrain is left at the pipeline's defaults", and the consequence was
    that every county here had ``slope_deg`` absent (so the pipeline's
    0.0 default removed the topographic term entirely) and sat at the
    default 50 km from the coast - which is not a neutral placeholder but
    a specific wrong claim, worth a marine exposure of exp(-0.1*50) on a
    county 1,000 km inland.

    ``footprint_terrain`` supplies measured coast geometry per cell and
    county-aggregated 3DEP slope and TPI. ``z0_m`` stays at the
    pipeline's default because that needs land cover, which is not read
    here; it is the one input to the roughness correction that is still
    uniform across this footprint, so that correction remains a global
    rescale here and AUC cannot see it. Said plainly rather than left for
    someone to infer from a flat score.
    """
    cells = [h3.latlng_to_cell(c.lat, c.lon, 9) for c in counties]
    frame = pd.DataFrame({
        "h3_index_res9": cells,
        "grid_cell_id": [c.fips for c in counties],
        "h3_res7": [h3.cell_to_parent(c, 7) for c in cells],
        "h3_res8": [h3.cell_to_parent(c, 8) for c in cells],
        "centroid_lat": [c.lat for c in counties],
        "centroid_lon": [c.lon for c in counties],
    })
    return footprint_terrain.overlay(frame)


def gridmet_wind(
    counties: list[County], start: datetime.date, end: datetime.date,
) -> pd.DataFrame:
    """Daily gridMET wind per county centroid, plus the raw baselines."""
    cache = SourceCache(root=CACHE / "gridmet")
    reader = GridMETReader(cache=cache)
    frames = []
    for county in counties:
        met = reader.read(ReadRequest(state=county.bbox, start=start, end=end))
        if met.empty:
            logger.warning("%s %s: no gridMET land cells; skipped",
                           county.state, county.name)
            continue
        cell = h3.latlng_to_cell(county.lat, county.lon, 9)
        # gridMET DOES carry wind direction - ``th``, mapped to
        # ``wind_direction_deg``. An earlier version of this function set it
        # to a constant 225 and said in a comment that the dataset had
        # none, which was simply false; the claim survived because
        # direction is not one of the five index terms, so nothing moved.
        # Fixed because the comparison has to be symmetric: the ASOS arms
        # get a real direction and so must this one.
        met = met.copy()
        if "wind_direction_deg" not in met.columns:
            raise RuntimeError(
                "gridMET read returned no wind_direction_deg; it comes from "
                "the 'th' variable, so check GridMETReader's variable list "
                "rather than substituting a constant here - a constant "
                "direction silently makes the persistence term untestable."
            )
        radians = np.radians(met["wind_direction_deg"])
        met["_east"] = np.sin(radians)
        met["_north"] = np.cos(radians)
        daily = met.groupby("date").agg(
            wind_speed_mps=("wind_speed_mps", "mean"),
            precipitation_mm=("precipitation_mm", "mean"),
            _east=("_east", "mean"),
            _north=("_north", "mean"),
        ).reset_index()
        # A VECTOR mean across the county's gridMET cells, for the same
        # reason the ASOS resampler uses one: a scalar mean of 350 and 10
        # degrees is 180, pointing the opposite way to both.
        daily["wind_direction_deg"] = np.where(
            np.hypot(daily["_east"], daily["_north"]) < 1e-12,
            np.nan,
            np.degrees(np.arctan2(daily["_east"], daily["_north"])) % 360.0,
        )
        daily = daily.drop(columns=["_east", "_north"])
        daily["h3_index_res9"] = cell
        daily["fips"] = county.fips
        daily["state"] = county.state
        daily["timestamp"] = pd.to_datetime(daily["date"])
        frames.append(daily)
    if not frames:
        raise RuntimeError("no gridMET data for any county")
    return pd.concat(frames, ignore_index=True)


def asos_observations(
    counties: list[County],
    networks: tuple[str, ...],
    start: datetime.date,
    end: datetime.date,
    *,
    quality_control: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Observations, the usable station table, and each county's station.

    Resolved in rounds rather than one pass. Dropping a station that
    returned nothing REASSIGNS its counties to their second-nearest
    station, which may never have been fetched - so the needed set has to
    be recomputed and the new stations fetched before the table can be
    handed on. One pass would leave those counties pointing at a station
    with no data, and ``asos.wind_panel`` would (correctly) refuse the run.
    """
    stations = asos.fetch_station_metadata(networks, cache_dir=ASOS_CACHE)
    # Excluded BEFORE assignment, not discovered afterwards: a station
    # whose archive does not span the window cannot answer, and finding
    # that out from an empty response means reassigning its counties and
    # fetching again. The rounds below still exist because the archive
    # dates are optimistic - a station can have a record and no WIND in it.
    stations = asos.stations_covering(
        stations, pd.Timestamp(start), pd.Timestamp(end),
    )
    print(f"  {len(stations)} stations with archive coverage for the window")
    latitudes = np.array([c.lat for c in counties])
    longitudes = np.array([c.lon for c in counties])

    observations = pd.DataFrame()
    fetched: set[str] = set()
    for round_number in range(1, 5):
        assignment = asos.nearest_station(latitudes, longitudes, stations)
        assignment["fips"] = [c.fips for c in counties]
        needed = sorted(set(assignment["station"]) - fetched)
        if not needed:
            break
        if round_number == 1:
            print(f"  {assignment['station'].nunique()} distinct stations "
                  f"for {len(counties)} counties; distance median "
                  f"{assignment['station_km'].median():.1f} km, p90 "
                  f"{assignment['station_km'].quantile(0.9):.1f} km")
        else:
            print(f"  round {round_number}: {len(needed)} reassigned "
                  f"station(s) still to fetch")
        # A small station batch on top of the reader's own year chunking.
        # The product of the two is what the service has to generate in one
        # response, and it refuses large ones by truncating after a long
        # delay rather than quickly.
        # allow_empty, because this request IS the availability probe: a
        # batch where every station turns out to be windless must report
        # that rather than abort the run.
        more = asos.fetch_observations(
            needed, pd.Timestamp(start), pd.Timestamp(end),
            station_batch=4, allow_empty=True, cache_dir=ASOS_CACHE,
            quality_control_reports=quality_control,
        )
        fetched |= set(needed)
        if not more.empty:
            observations = (
                more if observations.empty
                else pd.concat([observations, more], ignore_index=True)
            )
        observed = (
            set() if observations.empty
            else set(observations["station"].unique())
        )
        silent = sorted(set(assignment["station"]) - observed)
        if not silent:
            break
        print(f"  {len(silent)} station(s) returned nothing: {silent[:6]}")
        stations = stations[~stations["station"].isin(silent)]
        if stations.empty:
            raise RuntimeError("every station returned nothing")
    else:
        raise RuntimeError(
            "station assignment did not settle in 4 rounds; too many "
            "stations in these networks have no data for this window"
        )
    return observations, stations, assignment


def asos_wind(
    observations: pd.DataFrame,
    stations: pd.DataFrame,
    support: pd.DataFrame,
    freq: str,
    start: datetime.date,
    end: datetime.date,
) -> pd.DataFrame:
    """ASOS on a regular axis, one series per county cell, at ``freq``.

    Delegates to :func:`asos.wind_panel` rather than repeating the
    resample-and-assign here. That is deliberate: a validation harness that
    reimplements the adapter is measuring its own copy, so a defect in the
    shipped path would not show up in the numbers that are used to judge
    the shipped path.
    """
    panel = asos.wind_panel(
        observations, support, stations, freq=freq,
        start=pd.Timestamp(start),
        end=pd.Timestamp(end) + pd.Timedelta("23h"),
    )
    # The support frame carries the FIPS as grid_cell_id; one cell per
    # county is asserted rather than assumed, because two counties sharing
    # an H3 cell would be silently merged into one series.
    cell_to_fips = dict(
        zip(support["h3_index_res9"], support["grid_cell_id"], strict=True),
    )
    if len(cell_to_fips) != len(support):
        raise RuntimeError(
            "two counties share an H3 res-9 cell; their series would merge"
        )
    panel["fips"] = panel["h3_index_res9"].map(cell_to_fips)
    return panel


def run_arm(
    name: str,
    wind: pd.DataFrame,
    support: pd.DataFrame,
    samples_per_day: float,
    measured_gust: bool,
) -> pd.DataFrame:
    """One arm's hazard gold, aggregated to county-days.

    The hourly arm is reduced to a daily ``max`` of each output: the label
    is a county-DAY, and the worst conditions of the day are what a damage
    report responds to. Stated because it is a choice - a daily mean of an
    hourly index would systematically dilute a short event, which is the
    very thing the hourly arm exists to represent.
    """
    config = WindHazardModelConfig()
    config.cadence.samples_per_day = samples_per_day
    if NO_OUTLIER_CLIP:
        # p_low=0 / p_high=100 makes clip_outliers a no-op: the bounds
        # become the series min and max.
        config.outlier_percentile_low = 0.0
        config.outlier_percentile_high = 100.0
    if measured_gust:
        config.gust.measured_column = "gust_speed_mps"
    gold = WindHazardPipeline(config).run(wind, support)
    if gold.empty:
        raise RuntimeError(f"{name}: pipeline returned nothing")
    gold["date"] = pd.to_datetime(gold["timestamp"]).dt.normalize()
    numeric = [
        c for c in (
            "hazard_index", "dynamic_pressure_pa", "exceedance_count_7d",
            "variability_7d", "windowed_cumulative_7d", "fatigue_damage",
            "wind_speed_gust_mps", "gust_factor",
        ) if c in gold.columns
    ]
    daily = gold.groupby(["grid_cell_id", "date"])[numeric].agg(
        AGGREGATE,
    ).reset_index()
    daily = daily.rename(columns={"grid_cell_id": "fips"})
    return daily.rename(columns={c: f"{name}__{c}" for c in numeric})


def labels(
    counties: list[County], event_types: tuple[str, ...], years: range,
) -> pd.DataFrame:
    """County-day event flags for one set of Storm Events types."""
    gazetteer = county_centroids()
    frames = []
    for year in years:
        detail = SE.fetch_year(year, cache_dir=CACHE)
        resolved, _ = SE.county_day_events(detail, event_types, gazetteer)
        frames.append(resolved)
    events = pd.concat(frames, ignore_index=True)
    events["date"] = pd.to_datetime(events["date"])
    wanted = {c.fips for c in counties}
    events = events[events["fips"].isin(wanted)]
    return events[["fips", "date"]].drop_duplicates().assign(event=1)


def score(sample: pd.DataFrame, predictors: dict[str, str]) -> pd.DataFrame:
    """Blocked and pooled scores for every predictor on one footprint."""
    y = sample["event"].to_numpy()
    rows = []
    for label, column in predictors.items():
        if column not in sample.columns:
            continue
        values = sample[column].to_numpy(dtype=float)
        # A predictor that does not vary cannot correlate with anything,
        # and scores a tie-handling artefact that reads like weak signal.
        if not np.isfinite(spread_or_nan(values, label)):
            rows.append({"predictor": label, "column": column,
                         "auc_pooled": np.nan, "note": "does not vary"})
            continue
        by_year = S.blocked_scores(y, values, sample["year"], M.roc_auc)
        by_state = S.blocked_scores(y, values, sample["state"], M.roc_auc)
        rows.append({
            "predictor": label,
            "column": column,
            "auc_pooled": M.roc_auc(y, values),
            "ap_pooled": M.average_precision(y, values),
            "auc_by_year_mean": S.summarise(by_year)["mean"],
            "auc_by_state_mean": S.summarise(by_state)["mean"],
            "auc_by_state_std": S.summarise(by_state)["std"],
            "events": int(y.sum()),
            "rows": len(sample),
            "base_rate": float(y.mean()),
            "note": "",
        })
    return pd.DataFrame(rows).sort_values("auc_pooled", ascending=False)


def main(argv: list[str] | None = None) -> int:
    """Run all three arms and write the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counties-per-state", type=int, default=12)
    parser.add_argument(
        "--no-outlier-clip", action="store_true",
        help="disable Section 2's percentile clip, to measure what it "
             "costs. Same footprint either way, so the delta is the clip.",
    )
    parser.add_argument(
        "--raw-asos", action="store_true",
        help="skip asos.quality_control, to measure what it is worth. The "
             "county and station footprint is chosen from the same cached "
             "data either way, so a run with and a run without this flag "
             "are scored on IDENTICAL rows - which is the only way to "
             "attribute a difference to the quality control rather than to "
             "the footprint moving underneath it.",
    )
    parser.add_argument("--first-year", type=int, default=2015)
    parser.add_argument("--last-year", type=int, default=2017,
                        help="Scored years are first..last inclusive")
    parser.add_argument("--burn-in-days", type=int, default=120,
                        help="Days before the scored year, for climatology")
    parser.add_argument("--networks", default="OK_ASOS,KS_ASOS")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    networks = tuple(n.strip() for n in args.networks.split(","))
    states = tuple(n.split("_")[0] for n in networks)
    years = range(args.first_year, args.last_year + 1)
    start = datetime.date(args.first_year, 1, 1) - datetime.timedelta(
        days=args.burn_in_days,
    )
    end = datetime.date(args.last_year, 12, 31)

    counties = select_counties(states, args.counties_per_state)
    print(f"counties: {len(counties)} across {states}")
    print(f"window: {start} .. {end}; scored on "
          f"{args.first_year}-{args.last_year}")

    print("ASOS observations...")
    global NO_OUTLIER_CLIP
    NO_OUTLIER_CLIP = args.no_outlier_clip
    if NO_OUTLIER_CLIP:
        print("  --no-outlier-clip: Section 2 percentile clip DISABLED")

    observations, stations, assignment = asos_observations(
        counties, networks, start, end,
        quality_control=not args.raw_asos,
    )
    if args.raw_asos:
        print("  --raw-asos: quality control SKIPPED")
    print(f"  {len(observations):,} reports, "
          f"{observations['station'].nunique()} stations")

    print("gridMET...")
    grid_wind = gridmet_wind(counties, start, end)
    have = sorted(grid_wind["fips"].unique())
    counties = [c for c in counties if c.fips in set(have)]
    assignment = assignment[assignment["fips"].isin(set(have))]
    support = support_frame(counties)
    print(f"  {len(counties)} counties with both sources")

    print("arms...")
    arms = {}
    arms["gridmet_daily"] = run_arm(
        "gridmet_daily",
        grid_wind[grid_wind["fips"].isin({c.fips for c in counties})],
        support, 1.0, measured_gust=False,
    )
    print("  gridmet_daily done")
    daily_asos = asos_wind(observations, stations, support, "D", start, end)
    arms["asos_daily"] = run_arm(
        "asos_daily", daily_asos, support, 1.0, measured_gust=True,
    )
    print("  asos_daily done")
    hourly_asos = asos_wind(observations, stations, support, "1h", start, end)
    arms["asos_hourly"] = run_arm(
        "asos_hourly", hourly_asos, support, 24.0, measured_gust=True,
    )
    print("  asos_hourly done")

    # One footprint: inner-join every arm, so no predictor is scored on a
    # day another could not see. Scoring arms on different row sets is how
    # a difference in COVERAGE gets reported as a difference in skill.
    sample = arms["gridmet_daily"]
    for name in ("asos_daily", "asos_hourly"):
        sample = sample.merge(arms[name], on=["fips", "date"], how="inner")

    # Raw baselines on the same rows.
    # ``grid_wind`` already carries a ``date``; renaming ``timestamp`` onto
    # it would give the frame TWO columns of that name, and the duplicate
    # only surfaces several lines later as an unrelated-looking
    # "cannot assemble with duplicate keys" from pd.to_datetime.
    raw_grid = grid_wind[
        ["fips", "timestamp", "wind_speed_mps", "precipitation_mm"]
    ].rename(columns={
        "timestamp": "date",
        "wind_speed_mps": "gridmet_wind_speed_max",
        "precipitation_mm": "gridmet_precipitation",
    })
    raw_grid["date"] = pd.to_datetime(raw_grid["date"]).dt.normalize()
    sample = sample.merge(raw_grid, on=["fips", "date"], how="left")

    raw_asos = (
        hourly_asos.assign(
            date=pd.to_datetime(hourly_asos["timestamp"]).dt.normalize(),
        )
        .groupby(["fips", "date"])
        .agg(asos_peak_gust=("gust_speed_mps", "max"),
             asos_peak_wind=("wind_speed_mps", "max"))
        .reset_index()
    )
    sample = sample.merge(raw_asos, on=["fips", "date"], how="left")

    sample["year"] = pd.to_datetime(sample["date"]).dt.year
    sample = sample[sample["year"].isin(set(years))]
    fips_state = {c.fips: c.state for c in counties}
    sample["state"] = sample["fips"].map(fips_state)
    # ONE FOOTPRINT, enforced rather than asserted. ``metrics._clean``
    # drops non-finite rows PER PREDICTOR, so an arm with gaps would be
    # scored on fewer, easier rows than one without - and the hourly arm is
    # exactly the one with gaps, because an hour with no report is NaN by
    # design. Comparing arms on different row sets reports a difference in
    # COVERAGE as a difference in skill, which is the artefact this whole
    # harness exists to avoid.
    scored_columns = [c for c in PREDICTORS.values() if c in sample.columns]
    before = len(sample)
    sample = sample.dropna(subset=scored_columns)
    if len(sample) < before:
        print(f"  dropped {before - len(sample):,} of {before:,} county-days "
              f"({(before - len(sample)) / before:.1%}) where at least one "
              "predictor was missing, so every arm is scored on identical "
              "rows")
    # How many counties actually carry INDEPENDENT weather. Counties
    # sharing a nearest station get byte-identical series, so the effective
    # sample size is the station count, not the county count - which
    # matters for reading the fold spreads below as if they were
    # independent. Stated rather than left for the reader to work out.
    shared = assignment[assignment["fips"].isin(set(sample["fips"]))]
    print(f"footprint: {len(sample):,} county-days, "
          f"{sample['fips'].nunique()} counties, "
          f"{shared['station'].nunique()} distinct stations "
          f"({shared['station_km'].median():.1f} km median)")
    if shared["station"].nunique() < sample["fips"].nunique():
        print(f"  NOTE {sample['fips'].nunique() - shared['station'].nunique()}"
              " counties share a station with another, so their wind series "
              "are identical; the effective sample is the station count")

    tables = {}
    for tag, types in (("synoptic", SYNOPTIC), ("convective", CONVECTIVE)):
        flags = labels(counties, types, years)
        scored_sample = sample.merge(flags, on=["fips", "date"], how="left")
        scored_sample["event"] = scored_sample["event"].fillna(0).astype(int)
        if scored_sample["event"].sum() == 0:
            print(f"\n{tag}: NO events on this footprint; not scored")
            continue
        table = score(scored_sample, PREDICTORS)
        tables[tag] = table
        print(f"\n=== {tag}: {types} ===")
        print(f"{scored_sample['event'].sum()} event-days of "
              f"{len(scored_sample):,} ({scored_sample['event'].mean():.3%})")
        print(f"{'predictor':34s} {'AUC':>7s} {'AP':>7s} "
              f"{'byState':>8s} {'sd':>6s}")
        for _, row in table.iterrows():
            if row.get("note"):
                print(f"{row['predictor']:34s} {'--':>7s}   ({row['note']})")
                continue
            print(f"{row['predictor']:34s} {row['auc_pooled']:7.4f} "
                  f"{row['ap_pooled']:7.4f} "
                  f"{row['auc_by_state_mean']:8.4f} "
                  f"{row['auc_by_state_std']:6.4f}")
        table.to_csv(OUTPUT / f"scores_{tag}.csv", index=False)

    sample.to_parquet(OUTPUT / "sample.parquet", index=False)
    print(f"\nwrote {OUTPUT}")

    # The verdict, stated rather than left to the reader.
    for tag, table in tables.items():
        indices = table[table["predictor"].str.startswith("INDEX")]
        raws = table[table["predictor"].str.startswith("raw")]
        if indices.empty or raws.empty:
            continue
        best_index = indices.iloc[0]
        best_raw = raws.iloc[0]
        verdict = (
            "INDEX EARNS IT"
            if best_index["auc_pooled"] > best_raw["auc_pooled"]
            else "REJECTED"
        )
        print(f"\n{tag}: best index {best_index['predictor']} "
              f"{best_index['auc_pooled']:.4f} vs best raw "
              f"{best_raw['predictor']} {best_raw['auc_pooled']:.4f} "
              f"-> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
