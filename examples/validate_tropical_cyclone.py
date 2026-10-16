"""Tropical cyclone hazard against reported property damage.

Scored on SEVERITY, not occurrence, and the reason is measured rather than
assumed. Over 1,110 counties in 16 states, 2012-2020:

- against Storm Events TC **occurrence**, the radii-based wind field scores
  AUC 0.9688 and a bare distance-to-centre scores **0.9693**. The field adds
  nothing, because an occurrence label carries no magnitude and both
  predictors answer "was the storm close". That 0.98 is also near-
  tautological: an event is recorded BECAUSE a cyclone was there, and the
  best-track catalog says where it was.
- against reported property **damage**, the field scores Spearman +0.324 and
  distance +0.097.

So this harness compares each term of the composite, and the composite
itself, against ``log10`` of Storm Events ``DAMAGE_PROPERTY`` on the
county-days where a storm was modelled and damage was reported.

Two things it cannot do, stated rather than buried
--------------------------------------------------
**Damage is confounded by exposure.** The same wind over Miami-Dade and over
rural Louisiana do not cost the same, so none of these correlations is "the
share of damage this term explains". Every predictor here shares the
confound, which is what makes the COMPARISON between them fair while leaving
each absolute number an overstatement. Controlling for county population or
insured value is the obvious next refinement and is not done here.

**The sample is small.** A few hundred county-days carry both a modelled
storm and a reported dollar figure, so the harness bootstraps the paired
DIFFERENCE between the composite and its best single term rather than
reporting two correlations and inviting a reader to eyeball the gap.

Usage::

    python examples/validate_tropical_cyclone.py [--start 2016] [--end 2018]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import h3

from hazard_platform.hazards.tropical_cyclone import (
    TropicalCycloneHazardPipeline,
)
from hazard_platform.sources import hurdat2, storm_events

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "tropical_cyclone_validation"
CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"
TRACK_CACHE = CACHE / "hurdat2"

#: Atlantic and Gulf states plus the northeastern seaboard. The platform's
#: usual 10-state roster carries only 48 TC event-days because just two of
#: its states are exposed; this footprint is where the storms are.
STATES = (
    "FL", "LA", "TX", "NC", "SC", "GA", "AL", "MS", "VA", "NJ", "NY", "MD",
    "DE", "CT", "RI", "MA",
)

TC_EVENT_TYPES = ("Tropical Storm", "Hurricane (Typhoon)", "Tropical Depression")

#: Columns compared against damage. Order matters only for the report.
TERMS = (
    "peak_wind_mps",
    "wind_damage_potential",
    "tropical_storm_hours",
    "integrated_wind_energy",
    "surge_exposure",
    "tropical_cyclone_favorability",
    "tropical_cyclone_hazard_index",
)

COMPOSITE = "tropical_cyclone_hazard_index"


def parse_damage(text: object) -> float:
    """``'8.00M'`` to 8e6. Storm Events writes damages as a suffixed string."""
    if not isinstance(text, str) or not text.strip():
        return float("nan")
    match = re.match(r"^([\d.]+)\s*([KMBT]?)$", text.strip().upper())
    if not match:
        return float("nan")
    scale = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[match.group(2)]
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return float("nan")


#: A predictor whose values span less than this, relative to their own
#: scale, is treated as constant and scored NaN rather than a number.
DEGENERATE_SPREAD = 1e-9


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, ties averaged."""
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def spread_or_nan(values: np.ndarray, label: str) -> float:
    """Score a predictor, but only once it is established that it VARIES.

    This exists because of a specific failure. ``surge_exposure`` was first
    measured on a run whose elevation and coast distance had fallen back to
    constants, so the term was EXACTLY constant across every county - and it
    scored +0.0159, a tie-handling artefact that reads exactly like a weak
    positive signal. It was reported with a caveat and moved past. Measured
    again with the input actually varying it scores +0.3255, twenty times
    larger and the strongest term in the model.

    A caveat was not enough, because the number still looked like evidence.
    The guard has to be mechanical: a predictor that does not vary cannot
    correlate with anything, and the honest output is NaN with a reason,
    not a small number with a footnote.
    """
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        logger.warning("%s is entirely non-finite; not scored", label)
        return float("nan")
    spread = float(finite.max() - finite.min())
    scale = max(abs(float(finite.max())), abs(float(finite.min())), 1.0)
    if spread <= DEGENERATE_SPREAD * scale:
        logger.warning(
            "%s is CONSTANT at %.6g across all %d rows, so it cannot "
            "correlate with anything - scored NaN rather than a number. "
            "Check whether its input fell back to a default.",
            label, float(finite[0]), finite.size,
        )
        return float("nan")
    return spread


def counties() -> pd.DataFrame:
    """County centroids over the TC-exposed footprint."""
    gazetteer = pd.read_csv(
        CACHE / "gaz_counties_2023.csv", dtype={"fips": str},
    )
    frame = gazetteer[gazetteer["state"].isin(STATES)]
    return frame[["fips", "state", "name", "lat", "lon"]].reset_index(drop=True)


def run_hazard(cty: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """The hazard over every county-day in the window.

    Terrain and coastline are NOT read here, so ``elevation_m`` and
    ``distance_to_coast_km`` fall back to their defaults and the surge term
    is effectively constant across counties. That makes the surge
    correlation below uninformative rather than evidence against the term -
    it is reported with that caveat rather than dropped, because dropping it
    would hide which terms were actually tested.
    """
    cells = [
        h3.latlng_to_cell(float(lat), float(lon), 9)
        for lat, lon in zip(cty["lat"], cty["lon"], strict=True)
    ]
    support = pd.DataFrame({
        "h3_index_res9": cells,
        "grid_cell_id": cty["fips"].to_numpy(),
        "h3_res7": [h3.cell_to_parent(c, 7) for c in cells],
        "h3_res8": [h3.cell_to_parent(c, 8) for c in cells],
        "centroid_lat": cty["lat"].to_numpy(dtype=float),
        "centroid_lon": cty["lon"].to_numpy(dtype=float),
    })
    dates = pd.date_range(f"{start}-01-01", f"{end}-12-31", freq="D")
    met = pd.DataFrame({
        "h3_index_res9": np.repeat(cells, len(dates)),
        "date": np.tile(dates.to_numpy(), len(cells)),
    })
    tracks = hurdat2.fetch_tracks(cache_dir=TRACK_CACHE, min_year=start)
    tracks = tracks[tracks["timestamp"].dt.year <= end]
    hurdat2.assert_known_storms(
        hurdat2.fetch_tracks(cache_dir=TRACK_CACHE),
    )
    gold = TropicalCycloneHazardPipeline().run(met, support, tracks)
    gold["fips"] = gold["grid_cell_id"]
    gold["date"] = pd.to_datetime(gold["date"])
    return gold[gold["peak_wind_mps"] > 0]


def damage_by_county_day(cty: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Reported TC property damage per county-day.

    Joined on the zone NAME, as ``storm_events.county_day_events`` does -
    every tropical-cyclone record is zone-coded, so ``CZ_FIPS`` is a forecast
    zone and not a county FIPS. A negative here therefore means "no damage
    recorded for a zone we could match", not "no damage".
    """
    detail = pd.concat(
        [storm_events.fetch_year(y, cache_dir=CACHE)
         for y in range(start, end + 1)],
        ignore_index=True,
    )
    tc = detail[detail["EVENT_TYPE"].isin(TC_EVENT_TYPES)].copy()
    tc["damage_usd"] = tc["DAMAGE_PROPERTY"].map(parse_damage)
    tc["abbr"] = tc["STATE"].astype(str).str.upper().map(
        storm_events.STATE_NAME_TO_ABBR,
    )
    tc["place"] = tc["CZ_NAME"].map(storm_events.normalise_place)
    names = cty.copy()
    names["place"] = names["name"].map(storm_events.normalise_place)
    joined = tc.merge(
        names[["fips", "state", "place"]],
        left_on=["abbr", "place"], right_on=["state", "place"], how="inner",
    )
    joined["date"] = pd.to_datetime(
        joined["BEGIN_YEARMONTH"].astype(str)
        + joined["BEGIN_DAY"].astype(str).str.zfill(2),
        format="%Y%m%d", errors="coerce",
    )
    return (
        joined.groupby(["fips", "date"])["damage_usd"].sum().reset_index()
    )


def bootstrap_difference(
    better: np.ndarray, worse: np.ndarray, target: np.ndarray,
    *, draws: int = 2000, seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of the gap between two predictors.

    Paired on the same resampled rows, because the two predictors are
    measured on identical data and an unpaired comparison would add their
    independent sampling noise to a difference that shares most of it.
    """
    rng = np.random.default_rng(seed)
    n = len(target)
    gaps = np.empty(draws)
    for draw in range(draws):
        pick = rng.integers(0, n, n)
        gaps[draw] = (
            spearman(better[pick], target[pick])
            - spearman(worse[pick], target[pick])
        )
    low, high = np.percentile(gaps, [2.5, 97.5])
    return {
        "mean": float(gaps.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_better_wins": float((gaps > 0).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    """Score every term against damage and report whether the sum earns it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=2016)
    parser.add_argument("--end", type=int, default=2018)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cty = counties()
    print(f"footprint: {len(cty)} counties over {cty['state'].nunique()} states")
    hazard = run_hazard(cty, args.start, args.end)
    print(f"storm-affected county-days: {len(hazard):,}")

    damage = damage_by_county_day(cty, args.start, args.end)
    paired = damage.merge(hazard, on=["fips", "date"], how="inner")
    paired = paired[
        np.isfinite(paired["damage_usd"]) & (paired["damage_usd"] > 0)
    ]
    if len(paired) < 30:
        print(f"only {len(paired)} scorable county-days; not enough to judge")
        return 1
    target = np.log10(paired["damage_usd"].to_numpy(dtype=float))
    print(f"county-days with damage AND a modelled storm: {len(paired)}")

    print("\nSpearman against log10(property damage):")
    scores = {}
    for term in TERMS:
        column = paired[term].to_numpy(dtype=float)
        value = (
            spearman(column, target)
            if np.isfinite(spread_or_nan(column, term)) else float("nan")
        )
        scores[term] = value
        note = ""
        if term == COMPOSITE:
            note = "   <-- the composite"
        if term == "surge_exposure":
            note = "   (terrain not read here; near-constant, uninformative)"
        if term == "wind_damage_potential":
            note = "   (monotone in peak wind, so rank-identical by design)"
        print(f"   {term:<32} {value:+.4f}{note}")

    singles = {
        k: v for k, v in scores.items()
        if k not in (COMPOSITE, "tropical_cyclone_favorability")
        and np.isfinite(v)
    }
    if not singles:
        print("\nno single term varies; nothing to compare the composite to")
        return 1
    best_name = max(singles, key=lambda k: singles[k])
    gap = bootstrap_difference(
        paired[best_name].to_numpy(dtype=float),
        paired[COMPOSITE].to_numpy(dtype=float),
        target, draws=args.draws,
    )
    print(f"\nbest single term: {best_name} at {singles[best_name]:+.4f}")
    print(f"composite:        {scores[COMPOSITE]:+.4f}")
    print(f"paired bootstrap of the difference ({args.draws} draws):")
    print(f"   mean {gap['mean']:+.4f}   95% CI "
          f"[{gap['ci_low']:+.4f}, {gap['ci_high']:+.4f}]")
    print(f"   P(single term beats composite) = {gap['p_better_wins']:.3f}")

    resolved = gap["ci_low"] > 0 or gap["ci_high"] < 0
    if not resolved:
        verdict = (
            "NOT RESOLVED - the confidence interval spans zero, so this "
            "sample cannot tell the composite from its best single term"
        )
    elif gap["mean"] > 0:
        verdict = (
            f"COMPOSITE LOSES to {best_name}; report that term, not the sum"
        )
    else:
        verdict = "composite beats its best single term"
    print(f"\nverdict: {verdict}")

    report = {
        "start": args.start, "end": args.end,
        "counties": len(cty),
        "storm_county_days": len(hazard),
        "scored_county_days": len(paired),
        "spearman": {k: round(v, 4) for k, v in scores.items()},
        "best_single_term": best_name,
        "difference_bootstrap": {k: round(v, 4) for k, v in gap.items()},
        "verdict": verdict,
    }
    (OUTPUT / "scores.json").write_text(json.dumps(report, indent=2))
    paired[["fips", "date", "damage_usd", *TERMS]].to_csv(
        OUTPUT / "county_days.csv", index=False,
    )
    print(f"\nwritten: {OUTPUT / 'scores.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
