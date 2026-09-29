"""Validate the exposed ice load against NOAA Storm Events ice storms.

Companion to ``validate_drought_usdm.py``, and the reason
``foundation/accretion`` exists: the Ice hazard used to persist only a
domain-relative index, so there was nothing absolute to test. This asks whether
the modelled ice load discriminates county-days on which the National Weather
Service recorded an ice storm.

The question this is really designed to answer
----------------------------------------------
Not just "does ice have skill" but **does the ABSOLUTE load discriminate better
than the domain-relative index it was added alongside?** Both are scored here on
the same sample. If the index wins, the accretion model adds nothing; if the
load wins, the exposure was worth doing.

Why these counties
------------------
The 50 counties used for drought yield only 24 ice-storm county-days in nine
years - too few for a stable score, and blocked folds would be mostly empty. Ice
storms concentrate in the southern Plains and mid-South, so the sample is drawn
there instead. Choosing the sample for the phenomenon rather than for
convenience is the same lesson California taught the drought validation.

Why the cold season only
------------------------
Scoring June gives the model credit for knowing that July is not icy, which is
not the skill in question. The sample is restricted to November-March.

What the label is and is not
----------------------------
A reported Ice Storm, resolved to a county. Storm Events codes every ice storm by
NWS forecast ZONE, and about 14 % of zone names cannot be matched to a county, so
a negative label means "no ice storm recorded for a zone we could match", not "no
ice accretion occurred". The database also records REPORTED damage, so a storm
over empty land may be missing. Both push measured skill down, not up.

Usage::

    python examples/validate_ice_storm_events.py [--counties-per-state 4]
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import datetime
import json
import logging
import sys
from pathlib import Path

import h3
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from validate_drought_usdm import County, county_centroids

from hazard_platform.hazards.ice.pipeline import IceHazardPipeline
from hazard_platform.sources import storm_events as SE
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.gridmet import GridMETReader
from hazard_platform.validation import metrics as M
from hazard_platform.validation import splits as S

logger = logging.getLogger("validate_ice")

CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"
OUTPUT = Path(__file__).parent / "demo_outputs" / "ice_validation"

#: The ice belt: the states with the most recorded ice storms. Chosen for where
#: the phenomenon is, not for where data was already cached.
STATES = ("TX", "OK", "TN", "AR", "MO", "KY", "NC", "SC", "KS", "IL")

START = datetime.date(2010, 1, 1)
END = datetime.date(2020, 12, 31)
SCORE_FROM = datetime.date(2012, 1, 1)      # monthly climatology burn-in

#: November-March. See the module docstring.
COLD_MONTHS = (11, 12, 1, 2, 3)

EVENT_TYPES = ("Ice Storm",)

#: The absolute quantities the accretion model adds, then the index they are
#: being compared against, then baselines.
PREDICTORS = (
    "standing_radial_ice_mm",
    "radial_ice_mm",
    "ice_load_kg_m",
    "ice_hazard_index",
)
BASELINES = ("precipitation", "neg_mean_temperature", "cold_and_wet")


def select_ice_counties(per_state: int) -> list[County]:
    """Counties spread across each ice-belt state by longitude."""
    frame = county_centroids()
    chosen: list[County] = []
    for state in STATES:
        pool = frame[frame["state"] == state].sort_values("lon").reset_index(drop=True)
        if pool.empty:
            continue
        take = min(per_state, len(pool))
        for i in dict.fromkeys(np.linspace(0, len(pool) - 1, take).round().astype(int)):
            row = pool.loc[i]
            chosen.append(County(str(row.fips).zfill(5), row["name"], state,
                                 float(row.lat), float(row.lon)))
    return chosen


def select_case_control_counties(
    labels: pd.DataFrame, per_group: int, *, seed: int = 17,
) -> list[County]:
    """Counties that DID experience ice storms, plus matched controls.

    Ice storms are spatially rare: nationally a county averages about 0.09
    ice-storm days a year, so 40 counties over 9 years yields ~30 events - too
    few to separate two predictors whose AUCs differ by 0.14 when the fold
    spread is 0.11. Sampling counties at random cannot fix that; sampling where
    the events are can.

    This is case-control (choice-based) sampling on COUNTIES. Every county that
    recorded at least one ice storm is a candidate case; controls are drawn from
    the same states among counties that recorded none, so the comparison is not
    confounded by climate region. Day-level labels are untouched - all cold-season
    days of each selected county enter the sample.

    The consequence, stated because it changes which metrics mean anything:
    **AUC stays valid** under this design because it is rank-based and does not
    depend on prevalence, while **average precision does NOT** - its no-skill
    floor is the base rate, and the base rate here is engineered. AP is
    reported but must not be read as a precision anyone would get in operation.
    """
    frame = county_centroids()
    event_fips = set(labels["fips"].unique())
    rng = np.random.default_rng(seed)

    cases = frame[frame["fips"].isin(event_fips)]
    states = sorted(cases["state"].unique())
    controls = frame[
        (~frame["fips"].isin(event_fips)) & (frame["state"].isin(states))
    ]

    def _draw(pool: pd.DataFrame, n: int) -> list[County]:
        if pool.empty:
            return []
        take = min(n, len(pool))
        idx = rng.choice(len(pool), size=take, replace=False)
        return [
            County(str(pool.iloc[i].fips).zfill(5), pool.iloc[i]["name"],
                   pool.iloc[i]["state"], float(pool.iloc[i].lat),
                   float(pool.iloc[i].lon))
            for i in idx
        ]

    picked = _draw(cases, per_group) + _draw(controls, per_group)
    logger.info(
        "case-control: %d counties from %d with a recorded ice storm, "
        "%d controls drawn from the same %d states",
        min(per_group, len(cases)), len(cases),
        min(per_group, len(controls)), len(states),
    )
    return picked


def run_ice_for_county(county: County, cache: SourceCache) -> pd.DataFrame | None:
    """Daily ice gold for one county's gridMET cells."""
    met = GridMETReader(cache=cache).read(
        ReadRequest(state=county.bbox, start=START, end=END),
    )
    points = met[["centroid_lat", "centroid_lon"]].drop_duplicates().reset_index(
        drop=True,
    )
    points["h3_index_res9"] = [
        h3.latlng_to_cell(float(la), float(lo), 9)
        for la, lo in zip(points["centroid_lat"], points["centroid_lon"], strict=True)
    ]
    met = met.merge(points, on=["centroid_lat", "centroid_lon"], how="left")
    gold = IceHazardPipeline().run(met, points)
    gold["date"] = pd.to_datetime(gold["date"])
    numeric = [c for c in (*PREDICTORS, "precipitation", "mean_temperature")
               if c in gold.columns]
    daily = gold.groupby("date")[numeric].mean().reset_index()
    daily["fips"] = county.fips
    daily["state"] = county.state
    return daily


def add_baselines(sample: pd.DataFrame) -> pd.DataFrame:
    """Single-variable baselines the accretion model has to beat."""
    out = sample.copy()
    if "mean_temperature" in out:
        # Cold alone. An ice model that merely detects cold is a thermometer.
        out["neg_mean_temperature"] = -out["mean_temperature"]
    if {"precipitation", "mean_temperature"} <= set(out.columns):
        # Cold AND wet, the crudest possible ice proxy: precipitation weighted
        # by how near freezing the day was. If this matches the accretion model,
        # the physics added nothing.
        nearness = np.exp(-((out["mean_temperature"]) ** 2) / (2.0 * 3.0**2))
        out["cold_and_wet"] = out["precipitation"] * nearness
    return out


def score(sample: pd.DataFrame) -> pd.DataFrame:
    """Pooled and blocked scores for every predictor and baseline."""
    y = sample["ice_storm"].to_numpy()
    records = []
    for name in (*PREDICTORS, *BASELINES):
        if name not in sample:
            continue
        s = sample[name].to_numpy(dtype=float)
        by_year = S.blocked_scores(y, s, sample["year"], M.roc_auc)
        by_state = S.blocked_scores(y, s, sample["state"], M.roc_auc)
        records.append({
            "predictor": name,
            "is_baseline": name in BASELINES,
            "auc_pooled": M.roc_auc(y, s),
            "ap_pooled": M.average_precision(y, s),
            "auc_by_year_mean": S.summarise(by_year)["mean"],
            "auc_by_year_std": S.summarise(by_year)["std"],
            "auc_by_state_mean": S.summarise(by_state)["mean"],
            "auc_by_state_std": S.summarise(by_state)["std"],
            "year_folds_measurable": S.summarise(by_year)["folds_measurable"],
            "state_folds_measurable": S.summarise(by_state)["folds_measurable"],
        })
    return pd.DataFrame(records).sort_values("auc_pooled", ascending=False)


def main(argv: list[str] | None = None) -> int:
    """Run the ice validation end to end and write the score table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counties-per-state", type=int, default=4)
    ap.add_argument(
        "--case-control", type=int, default=0,
        help="counties per group for case-control sampling; 0 uses the "
             "geographic spread instead",
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Storm Events labels...")
    gaz = county_centroids()
    events, reports = [], []
    for year in range(START.year, END.year + 1):
        detail = SE.fetch_year(year, cache_dir=CACHE)
        resolved, report = SE.county_day_events(detail, EVENT_TYPES, gaz)
        events.append(resolved)
        reports.append(report)
    labels = pd.concat(events, ignore_index=True)
    match = float(np.mean([r.get("name_match_fraction", np.nan) for r in reports]))
    print(f"  {len(labels)} county-event-days nationally; "
          f"zone-name match {match:.1%}")

    if args.case_control:
        counties = select_case_control_counties(labels, args.case_control)
        print(f"counties: {len(counties)} by case-control sampling")
    else:
        counties = select_ice_counties(args.counties_per_state)
        print(f"counties: {len(counties)} across {len(STATES)} ice-belt states")

    wanted = {c.fips for c in counties}
    labels = labels[labels["fips"].isin(wanted)]
    print(f"  {len(labels)} within the sampled counties")

    cache = SourceCache(root=CACHE / "gridmet")

    def one(county: County) -> pd.DataFrame | None:
        try:
            return run_ice_for_county(county, cache)
        except Exception as exc:
            logger.warning("%s %s failed: %s: %s", county.state, county.name,
                           type(exc).__name__, exc)
            return None

    print(f"met + ice for {len(counties)} counties ({args.workers} workers)...")
    frames = []
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(one, counties), start=1):
            if result is not None and not result.empty:
                frames.append(result)
            if i % 5 == 0 or i == len(counties):
                print(f"  {i}/{len(counties)} counties, {len(frames)} with data")
    if not frames:
        print("no county produced data; nothing to score")
        return 1

    sample = pd.concat(frames, ignore_index=True)
    sample["year"] = sample["date"].dt.year
    sample["month"] = sample["date"].dt.month
    sample = sample[sample["date"] >= pd.Timestamp(SCORE_FROM)]
    sample = sample[sample["month"].isin(COLD_MONTHS)].reset_index(drop=True)

    flags = labels.assign(ice_storm=True)[["fips", "date", "ice_storm"]]
    sample = sample.merge(flags, on=["fips", "date"], how="left")
    sample["ice_storm"] = sample["ice_storm"].fillna(value=False).astype(bool)
    sample = add_baselines(sample)

    print(f"\nscoring sample: {len(sample)} cold-season county-days, "
          f"{int(sample.ice_storm.sum())} with a reported ice storm "
          f"(base rate {sample.ice_storm.mean():.3%}), "
          f"{sample.fips.nunique()} counties, {sample.year.nunique()} years")

    table = score(sample)
    sample.to_parquet(OUTPUT / "sample.parquet", index=False)
    table.to_csv(OUTPUT / "scores.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "states": list(STATES), "counties": len(counties),
        "start": str(START), "end": str(END), "score_from": str(SCORE_FROM),
        "cold_months": list(COLD_MONTHS), "event_types": list(EVENT_TYPES),
        "zone_name_match_fraction": match,
        "case_control_per_group": args.case_control,
    }, indent=2))

    print(f"\n{'predictor':28s} {'AUC':>6} {'AP':>7} {'AUCyr':>7} {'+-':>5} "
          f"{'AUCst':>7} {'+-':>5}")
    for _, r in table.iterrows():
        mark = "  (baseline)" if r.is_baseline else ""
        print(f"{r.predictor:28s} {r.auc_pooled:6.3f} {r.ap_pooled:7.4f} "
              f"{r.auc_by_year_mean:7.3f} {r.auc_by_year_std:5.3f} "
              f"{r.auc_by_state_mean:7.3f} {r.auc_by_state_std:5.3f}{mark}")
    print(f"\nno-skill AP = base rate = {sample.ice_storm.mean():.4f}")
    print(f"written: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
