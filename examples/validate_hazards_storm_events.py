"""Validate the untested hazards against NOAA Storm Events outcomes.

Two of sixteen models had ever been compared with reality. This widens that as
far as the available ground truth honestly allows, using the same method the
drought and ice validations established: county-day labels, trivial baselines
the model has to beat, and folds blocked by year and by state.

Which hazards, and against what
-------------------------------
Storm Events types are matched to the hazard that claims to predict them:

    wind     High Wind, Strong Wind      - NOT Thunderstorm Wind: that is a
                                           convective gust, and this model runs
                                           on daily gridMET which cannot resolve
                                           one. Scoring it would be scoring the
                                           model on a phenomenon it does not see.
    snow     Heavy Snow, Winter Storm, Blizzard, Lake-Effect Snow
    thermal  Excessive Heat, Heat, Extreme Cold/Wind Chill, Cold/Wind Chill
    flood    Flood, Flash Flood
    soil     Flood, Flash Flood          - a PROXY, and a loose one: saturated
                                           soil contributes to flooding but does
                                           not cause it alone, so a modest score
                                           here means less than the same number
                                           would for flood itself.

The baseline is the point
-------------------------
Every hazard is scored against the single raw variable it is mostly built from -
wind speed for wind, precipitation for flood, temperature for thermal. These are
not strawmen. If a multi-term composite cannot beat the one input it is
elaborating, the elaboration is not earning anything, which is exactly what the
ice validation found. Expect several of these to be close.

What a good score here does and does not mean
---------------------------------------------
These labels are REPORTED damage, not measurements: a windstorm over empty land
may never appear, reporting practice varies by NWS office and has changed over
time, and zone-coded events lose about 14 % to name matching. All of that pushes
measured skill DOWN, so a low score is ambiguous between a weak model and a
sparse label. A high score is not ambiguous.

Usage::

    python examples/validate_hazards_storm_events.py [--counties-per-state 5]

Determinism, verified rather than assumed
-----------------------------------------
Two independent runs of this harness over the same 20-county roster produce
**bitwise identical** output: every numeric column of ``sample.parquet`` and
all twelve scores agree exactly. Worth pinning, because the run is threaded
and the measured-layer memo in ``examples/real_support.py`` has a
check-then-act race: with six workers, six threads call ``load()`` before any
of them populates ``_LAYER_MEMO``, so the 3DEP read happens six times instead
of once. That is wasted work - one redundant DEM read per worker - and it is
NOT a correctness problem, because every thread is asked for the same state,
resolution and pixel size and so computes the same layers. The determinism
check is what establishes that rather than arguing it.

A caution on comparing scores across time
-----------------------------------------
The committed ``scores.csv`` ages even when nobody touches this file. Between
the 2026-09-30 run and the 2026-10-08 one, soil moved **0.7191 -> 0.7335**,
flood 0.8848 -> 0.8845 and wind +0.0003, while snow and thermal were
identical; frost_heave vanished because it had been removed from
:data:`TARGETS` after the earlier run. The soil delta is attributable to the
commit window and **not** to any single commit that has been identified - an
earlier note claimed the DEM corrections, which the RI gold comparison argues
against, since soil moved 0.0000 there on measured Rhode Island terrain. So:
date a committed artefact against the commits in its window before
attributing a delta, and do not narrow the attribution further than the
evidence does.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import datetime
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import h3
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from validate_drought_usdm import (
    County,
    county_centroids,
)

from hazard_platform.sources import storm_events as SE
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.gridmet import GridMETReader
from hazard_platform.validation import metrics as M
from hazard_platform.validation import splits as S

logger = logging.getLogger("validate_storm_events")

CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"
OUTPUT = Path(__file__).parent / "demo_outputs" / "storm_events_validation"

#: Reuse the drought county set: its gridMET is already cached, and it spans ten
#: states chosen for climate diversity, which is what the by-state fold needs.
#: The raw gold columns the thermal composite is built from, in the order the
#: weights c1..c8 apply. Retained by the harness so the composite can be
#: re-weighted against observed heat and cold labels.
THERMAL_TERMS = (
    "mean_temperature",                 # c1
    "diurnal_temperature_range",        # c2
    "solar_thermal_loading",            # c3
    "hot_day_count_30d",                # c4
    "freeze_day_count_30d",             # c5
    "cumulative_thermal_exposure_30d",  # c6
    "chronic_thermal_functional",       # c7
    "temperature_anomaly",              # c8
)

#: The terms each composite actually blends, named by their GOLD column.
#:
#: The pipelines min-max normalise these into ``_*_norm`` intermediates and
#: drop those before writing gold, so a fit has to start from the source
#: columns and renormalise. Carrying only the final index instead - which is
#: what this harness did for every target but thermal - means a fit can only
#: blend the POST-SIGMOID output, which is both a weaker test and a different
#: model shape from the repo's ``sigmoid(weighted sum - center)`` convention.
#: Four composites that fail to beat one of their own inputs cannot be
#: diagnosed, let alone refitted, without these.
WIND_TERMS = (
    "dynamic_pressure_pa",        # c1
    "exceedance_count_7d",        # c2
    "variability_7d",             # c3
    "windowed_cumulative_7d",     # c4
    "fatigue_damage",             # c5
)

SNOW_TERMS = (
    "wet_snow_precipitation",       # c1
    "sticking_efficiency",          # c2
    "wetness_retention",            # c3
    "cumulative_snow_exposure_7d",  # c4
    "chronic_snow_functional",      # c5
    "snow_anomaly",                 # c6
)

SOIL_TERMS = (
    "saturation_ratio_adjusted",  # c1
    "exceedance_count_7d",        # c2
    "anomaly_theta",              # c3
    "cumulative_surplus_fc",      # c4
    "wet_day_count_7d",           # c5
)

FLOOD_TERMS = (
    "total_runoff_mm",              # c1
    "burst_intensity",              # c2
    "antecedent_wetness_index",     # c3
    "inundation_susceptibility",    # c4
    "ponding_proxy_mm",             # c5
    "shallow_groundwater_proxy",    # c6
)

STATES = ("RI", "MA", "KS", "NE", "CA", "GA", "AL", "MT", "CO", "OK")

START = datetime.date(2010, 1, 1)
END = datetime.date(2020, 12, 31)
SCORE_FROM = datetime.date(2012, 1, 1)      # climatology/spin-up burn-in

ALL_MONTHS = tuple(range(1, 13))
COLD_MONTHS = (11, 12, 1, 2, 3)


@dataclass(frozen=True)
class Target:
    """One hazard, the outcome it is scored against, and its baselines."""

    key: str
    label: str
    event_types: tuple[str, ...]
    #: Model columns to score. The first is treated as the headline index.
    predictors: tuple[str, ...]
    #: Raw MET inputs the model must beat to have earned its complexity.
    #: These are read from the meteorology frame.
    baselines: tuple[str, ...] = ()
    #: Bars that come from the hazard's OWN GOLD rather than from raw met -
    #: a single input the composite is computed from, prefixed like a
    #: predictor when scored.
    #:
    #: This distinction is not bureaucracy. ``liquid_precipitation_mm`` is
    #: flood's rain/snow partition of precipitation, produced by the flood
    #: pipeline and absent from gridMET, so declaring it as a met baseline
    #: could never have worked - and did not: the hand-kept carry list
    #: filtered it out against ``met.columns`` in silence, and flood was
    #: scored against ``precipitation`` alone for three weeks while
    #: appearing to face two bars. The repo's stated bar is "the best
    #: SINGLE predictor available, counting every individual component",
    #: so a component IS a legitimate bar; it just has to be fetched from
    #: the side that produces it.
    gold_baselines: tuple[str, ...] = ()
    months: tuple[int, ...] = ALL_MONTHS
    #: Stated where the label is a loose stand-in rather than the thing itself.
    proxy_note: str = ""
    #: Raw gold columns behind a composite index, retained so the composite
    #: can be re-weighted and re-scored against these labels without paying
    #: for another pipeline run. Prefixed like the predictors.
    components: tuple = ()
    #: Distinguishes two targets that score the SAME hazard against different
    #: outcomes - heat and cold, which this platform's thermal index handles
    #: asymmetrically. Defaults to ``key``.
    score_key: str = ""
    derived: dict = field(default_factory=dict)

    @property
    def tag(self) -> str:
        """Unique name for this target's label column and score rows."""
        return self.score_key or self.key


TARGETS: tuple[Target, ...] = (
    Target(
        key="wind", label="Wind",
        event_types=("High Wind", "Strong Wind"),
        predictors=("hazard_index",),
        baselines=("wind_speed_max", "gust_estimate"),
        components=WIND_TERMS,
    ),
    Target(
        key="snow", label="Wet Snow",
        event_types=("Heavy Snow", "Winter Storm", "Blizzard", "Lake-Effect Snow"),
        predictors=("snow_hazard_index",),
        baselines=("precipitation", "cold_and_wet"),
        months=COLD_MONTHS,
        components=SNOW_TERMS,
    ),
    # Heat and cold are scored SEPARATELY and deliberately. Pooling them hides
    # the defect: measured on a controlled -25 C to +40 C sweep this index runs
    # 0.237 at the cold extreme, 0.349 in the mild middle and 0.749 at the hot
    # extreme, so it ranks EXTREME COLD AS LESS HAZARDOUS THAN MILD WEATHER
    # despite carrying a freeze term. It is in practice a heat index. A pooled
    # label would average good heat skill against negative cold skill into one
    # mediocre number and lose the finding entirely.
    Target(
        key="thermal", label="Thermal (heat)",
        event_types=("Excessive Heat", "Heat"),
        # The SPLIT ARM first, the combined index beside it. Heat and cold
        # are opposite hazards - mean_temperature scores 0.9783 on heat and
        # 0.0584 on cold - so one scalar cannot serve both, and the
        # combined index lost to BOTH baselines. Keeping it listed means
        # the gain stays visible instead of disappearing once it ships.
        predictors=("thermal_heat_hazard_index", "thermal_hazard_index"),
        baselines=("temperature_max_c", "temperature_extremity"),
        components=THERMAL_TERMS,
        score_key="thermal_heat",
    ),
    Target(
        key="thermal", label="Thermal (cold)",
        event_types=("Extreme Cold/Wind Chill", "Cold/Wind Chill"),
        predictors=("thermal_cold_hazard_index",
                    "thermal_cold_hazard_index_tmean",
                    "thermal_hazard_index"),
        baselines=("neg_temperature_min_c", "temperature_extremity",
                   "neg_wind_chill_c"),
        score_key="thermal_cold",
    ),
    # NOT A TARGET, and the measurement is why. Frost/Freeze looked like the
    # one usable proxy for frost heave, and scoring it returned AUC 0.362 over
    # 46 events - below chance. That is this harness being wrong, not the model.
    #
    # The two quantities are in seasonal ANTI-PHASE. NWS issues Frost/Freeze as
    # an agricultural advisory about air temperature at crop height, so it peaks
    # in the growing shoulder seasons - nationally 1,815 warnings in April and
    # 1,147 in October against 99 in February - because by midwinter there is
    # nothing left to damage. Frost heave is a midwinter soil-mechanics process
    # needing sustained freezing, a frost-susceptible soil and water, and the
    # model's index peaks in February (0.153) and bottoms out in July (0.116).
    # The label peaks almost exactly where the model is lowest, which
    # manufactures anti-correlation out of two individually correct signals.
    #
    # Left here as a comment rather than deleted: a 0.362 is the kind of result
    # that invites "fixing" the model, and the thing that actually needed
    # fixing was the choice of target. Frost heave has no observed proxy in
    # Storm Events; measured soil heave or frost-depth observations would be
    # the real test.
    Target(
        key="flood", label="Flood Support",
        event_types=("Flood", "Flash Flood"),
        predictors=("flood_hazard_index",),
        baselines=("precipitation",),
        gold_baselines=("liquid_precipitation_mm",),
        components=FLOOD_TERMS,
    ),
    Target(
        key="soil", label="Soil Saturation",
        event_types=("Flood", "Flash Flood"),
        predictors=("hazard_index",),
        baselines=("precipitation",),
        components=SOIL_TERMS,
        proxy_note=(
            "Flooding is a LOOSE proxy for soil saturation: saturated soil "
            "contributes to a flood but does not cause one alone, and floods "
            "occur on unsaturated ground. Read a modest score here as weaker "
            "evidence than the same number for flood itself."
        ),
    ),
)


def declared_baselines() -> tuple[str, ...]:
    """Every baseline column any target asks for, in declaration order.

    The single source of truth for which raw met columns have to survive
    the aggregation to county-days. See the note in :func:`run_county`.
    """
    seen: dict[str, None] = {}
    for target in TARGETS:
        for name in target.baselines:
            seen.setdefault(name, None)
    return tuple(seen)


def _add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Baselines built from raw met, so each model faces a fair rival."""
    out = frame.copy()
    # The Wind pipeline keys on `timestamp` rather than `date`, because it was
    # written for sub-daily records; gridMET is daily and supplies only `date`.
    # Mapping one to the other lets it run, at the cost worth stating: the model
    # sees ONE record per day where it expects twenty-four, so any within-day
    # gust structure is invisible to it and its score here is a floor.
    #
    # That floor is now measurable rather than only assertable. The pipeline
    # accepts sub-daily input, and `examples/validate_wind_asos.py` runs the
    # same model on hourly ASOS observations against the same labels, so how
    # much of this hazard's score is cadence and how much is the model can be
    # read off directly. This harness deliberately stays on gridMET: it scores
    # six hazards on one shared met frame, and giving one of them a different
    # forcing would make its number incomparable with the rest.
    if "timestamp" not in out.columns and "date" in out.columns:
        out["timestamp"] = pd.to_datetime(out["date"])
    if "wind_speed_mps" in out:
        out["wind_speed_max"] = out["wind_speed_mps"]
        # A crude gust proxy, since gridMET carries no gust field.
        out["gust_estimate"] = out["wind_speed_mps"] * 1.7
    if {"precipitation_mm", "temperature_mean_c"} <= set(out.columns):
        nearness = np.exp(-(out["temperature_mean_c"] ** 2) / (2.0 * 3.0**2))
        out["cold_and_wet"] = out["precipitation_mm"] * nearness
        out["precipitation"] = out["precipitation_mm"]
    if "temperature_min_c" in out:
        out["neg_temperature_min_c"] = -out["temperature_min_c"]
    if {"temperature_min_c", "wind_speed_mps"} <= set(out.columns):
        # THE RAW QUANTITY THE COLD ARM IS NOW BUILT FROM, declared as its
        # own rival. A composite that cannot beat its own best single input
        # has not earned itself, and five composites here have already been
        # rejected on exactly that test - so the arm is held against the
        # NWS wind chill it is made of, not only against bare -t_min.
        from hazard_platform.foundation.energy_balance.kernels import (
            wind_chill_c,
        )

        out["neg_wind_chill_c"] = -wind_chill_c(
            out["temperature_min_c"].to_numpy(dtype=float),
            out["wind_speed_mps"].to_numpy(dtype=float),
        )
    if {"temperature_max_c", "temperature_min_c"} <= set(out.columns):
        # Distance from a comfortable 18 C in either direction: the simplest
        # possible statement of "thermally extreme". Declared as a baseline
        # by BOTH thermal targets - it was computed and carried for three
        # weeks while no target asked for it, so it was never a bar.
        out["temperature_extremity"] = np.maximum(
            out["temperature_max_c"] - 18.0, 18.0 - out["temperature_min_c"],
        )
    return out


def _runner(key: str) -> Callable[..., pd.DataFrame]:
    """The pipeline call for one hazard, imported lazily."""
    import generate_all_hazards as G

    return {spec.key: spec.runner for spec in G.HAZARDS}[key]


def run_county(county: County, cache: SourceCache) -> pd.DataFrame | None:
    """Every targeted hazard for one county, aggregated to county-days."""
    import generate_all_hazards as G

    from hazard_platform.config.loader import load_domain_config

    met = GridMETReader(cache=cache).read(
        ReadRequest(state=county.bbox, start=START, end=END),
    )
    points = met[["centroid_lat", "centroid_lon"]].drop_duplicates().reset_index(
        drop=True,
    )
    if met.empty or points.empty:
        # gridMET is a LAND surface dataset and the bounding box is a small
        # square around the Census gazetteer centroid, so a county whose
        # centroid falls over water yields no cells at all.
        #
        # ESSEX COUNTY MA WAS NOT SUCH A COUNTY, and this comment used to say
        # it was. It failed every run with "cannot reshape array of size 0",
        # which was read as the over-water case and explained here as a
        # centroid sitting in coastal water. It is not: its box subsets to
        # 3x4 land cells and 48,216 rows. One cached gridMET artefact -
        # ``vpd/2017``, one file in 30,582 - held 365 time steps ALL STAMPED
        # 1900-01-01, so slicing to the window returned nothing and the
        # reader raised on the reshape. A corrupt download wearing a
        # geographic explanation for three weeks.
        #
        # Two things follow. The reader now distinguishes an empty SPATIAL
        # subset (the real over-water case, which returns no rows for this
        # guard to catch) from an empty TIME axis (a bad artefact, which
        # raises and names the file). And the guard below was unreachable
        # for Essex either way, because the reader raised before returning
        # anything for ``met.empty`` to inspect.
        logger.warning(
            "%s %s: no gridMET land cells for the centroid box; skipping",
            county.state, county.name,
        )
        return None
    points["h3_index_res9"] = [
        h3.latlng_to_cell(float(a), float(o), 9)
        for a, o in zip(points["centroid_lat"], points["centroid_lon"], strict=True)
    ]
    met = met.merge(points, on=["centroid_lat", "centroid_lon"], how="left")
    met = _add_derived(met)

    grid = points.rename(columns={"h3_index_res9": "h3_index_res9"}).copy()
    grid["grid_cell_id"] = [f"c{i}" for i in range(len(grid))]
    grid["h3_res7"] = [h3.cell_to_parent(c, 7) for c in grid["h3_index_res9"]]
    grid["h3_res8"] = [h3.cell_to_parent(c, 8) for c in grid["h3_index_res9"]]
    ctx = G.RunContext(
        grid=grid, met=met, domain=load_domain_config(G.DOMAIN_CONFIG),
        start=START, end=END,
    )

    frames = []
    for key in dict.fromkeys(t.key for t in TARGETS):
        target = next(t for t in TARGETS if t.key == key)
        try:
            gold = _runner(key)(ctx)
        except Exception as exc:
            logger.warning("%s %s/%s failed: %s: %s", county.state, county.name,
                           target.key, type(exc).__name__, exc)
            continue
        gold["date"] = pd.to_datetime(gold["date"])
        # EVERY same-key target's predictors, not just the first one's.
        # Two targets share the key "thermal" - heat and cold - and each
        # now names its own arm. Collecting only ``target.predictors``
        # carried the heat arm and silently dropped the cold one, so the
        # cold arm could never be scored however well it performed. The
        # components and gold baselines were already gathered this way;
        # the predictors were the omission.
        wanted: list[str] = []
        for t in TARGETS:
            if t.key != key:
                continue
            wanted += [c for c in t.predictors if c not in wanted]
            wanted += [c for c in t.gold_baselines if c not in wanted]
            wanted += [c for c in t.components if c not in wanted]
        columns = [c for c in wanted if c in gold.columns]
        # A DECLARED PREDICTOR MISSING FROM GOLD IS FATAL, not a skip.
        # It means the harness and the pipeline disagree about what the
        # model emits, and the symptom is silence: the predictor simply
        # does not appear in the results table, so a model that was never
        # scored looks indistinguishable from one that has no result.
        #
        # This is the third instance of that shape here, after two
        # baselines that were declared and never carried. It cost a full
        # pipeline re-run: the thermal split arms were declared, the
        # pipeline emitted them, and only the FIRST same-key target's
        # predictors were collected - so the cold arm was dropped without
        # a word.
        declared = [
            c for t in TARGETS if t.key == key for c in t.predictors
        ]
        missing = [c for c in dict.fromkeys(declared) if c not in gold.columns]
        if missing:
            raise RuntimeError(
                f"{target.key} declares predictor(s) {missing} that its gold "
                f"frame does not contain; it has "
                f"{sorted(c for c in gold.columns if 'index' in c)}. Either "
                "the pipeline no longer emits them or the declaration is "
                "stale - do not let this pass, because an unscored model is "
                "indistinguishable from an absent result."
            )
        if not columns:
            logger.warning("%s: none of %s in gold", target.key, target.predictors)
            continue
        daily = gold.groupby("date")[columns].mean().reset_index()
        daily = daily.rename(columns={c: f"{target.key}__{c}" for c in columns})
        frames.append(daily.set_index("date"))

    if not frames:
        return None
    merged = pd.concat(frames, axis=1).reset_index()
    # DERIVED from what the targets declare, not hand-kept alongside them.
    # A hand-kept list has to be edited every time a baseline is added, and
    # when it is not the baseline is simply absent - which `score_target`
    # used to skip in silence. `temperature_max_c` and
    # `neg_temperature_min_c` were declared by the two thermal targets and
    # never carried, so thermal - the ONLY composite here that beats its
    # baseline - was never actually compared to one. Its 0.885 and 0.846
    # sat in a committed results table for three weeks with no bar beside
    # them. Deriving the list means declaring a baseline is sufficient.
    base_cols = [c for c in declared_baselines() if c in met.columns]
    if base_cols:
        met_daily = met.groupby("date")[base_cols].mean().reset_index()
        met_daily["date"] = pd.to_datetime(met_daily["date"])
        merged = merged.merge(met_daily, on="date", how="left")
    merged["fips"] = county.fips
    merged["state"] = county.state
    return merged


def score_target(sample: pd.DataFrame, target: Target) -> pd.DataFrame:
    """Blocked and pooled scores for one hazard's predictors and baselines."""
    label = f"event__{target.tag}"
    y = sample[label].to_numpy()
    rows = []
    candidates = [(f"{target.key}__{p}", False) for p in target.predictors]
    candidates += [(b, True) for b in target.baselines]
    candidates += [
        (f"{target.key}__{b}", True) for b in target.gold_baselines
    ]
    for name, is_baseline in candidates:
        if name not in sample.columns:
            if is_baseline:
                # Never a silent skip. A missing baseline does not weaken
                # the result, it REMOVES the bar - and a composite with no
                # bar beside it reads as having cleared one. This is how
                # thermal came to be the only apparent success here.
                gold_sourced = name.startswith(f"{target.key}__")
                where = (
                    f"the {target.key} gold frame (declare it in "
                    "gold_baselines and make sure the pipeline emits it)"
                    if gold_sourced
                    else "the met frame (see _add_derived)"
                )
                raise RuntimeError(
                    f"{target.tag} declares the baseline {name!r} but the "
                    f"sample has no such column. Add it to {where} - do not "
                    "drop the baseline, because scoring a composite against "
                    "nothing is how an unverified number ends up looking "
                    "verified."
                )
            logger.warning(
                "%s: predictor %s absent from the sample", target.tag, name,
            )
            continue
        values = sample[name].to_numpy(dtype=float)
        if not np.isfinite(values).any():
            continue
        by_year = S.blocked_scores(y, values, sample["year"], M.roc_auc)
        by_state = S.blocked_scores(y, values, sample["state"], M.roc_auc)
        rows.append({
            "hazard": target.tag, "predictor": name, "is_baseline": is_baseline,
            "auc_pooled": M.roc_auc(y, values),
            "ap_pooled": M.average_precision(y, values),
            "auc_by_year_mean": S.summarise(by_year)["mean"],
            "auc_by_year_std": S.summarise(by_year)["std"],
            "auc_by_state_mean": S.summarise(by_state)["mean"],
            "auc_by_state_std": S.summarise(by_state)["std"],
            "events": int(y.sum()), "rows": len(sample),
            "base_rate": float(y.mean()),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Validate every target hazard and write the score table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counties-per-state", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    frame = county_centroids()
    counties: list[County] = []
    for state in STATES:
        pool = frame[frame["state"] == state].sort_values("lon").reset_index(drop=True)
        if pool.empty:
            continue
        take = min(args.counties_per_state, len(pool))
        for i in dict.fromkeys(np.linspace(0, len(pool) - 1, take).round().astype(int)):
            row = pool.loc[i]
            counties.append(County(str(row.fips).zfill(5), row["name"],
                                   state, float(row.lat), float(row.lon)))
    print(f"counties: {len(counties)} across {len(STATES)} states")

    print("Storm Events labels...")
    wanted_types = tuple({t for target in TARGETS for t in target.event_types})
    events, match_rates = [], []
    for year in range(START.year, END.year + 1):
        detail = SE.fetch_year(year, cache_dir=CACHE)
        resolved, report = SE.county_day_events(detail, wanted_types, frame)
        events.append(resolved)
        match_rates.append(report.get("name_match_fraction", np.nan))
    labels = pd.concat(events, ignore_index=True)
    print(f"  {len(labels):,} county-event-days nationally; "
          f"zone-name match {np.nanmean(match_rates):.1%}")

    cache = SourceCache(root=CACHE / "gridmet")

    def one(county: County) -> pd.DataFrame | None:
        try:
            return run_county(county, cache)
        except Exception as exc:
            logger.warning("%s %s failed: %s: %s", county.state, county.name,
                           type(exc).__name__, exc)
            return None

    print(f"running {len(TARGETS)} hazards over {len(counties)} counties "
          f"({args.workers} workers)...")
    frames = []
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(one, counties), start=1):
            if result is not None and not result.empty:
                frames.append(result)
            if i % 5 == 0 or i == len(counties):
                print(f"  {i}/{len(counties)} counties, {len(frames)} with data")
    if not frames:
        print("no county produced data")
        return 1

    sample = pd.concat(frames, ignore_index=True)
    sample["year"] = sample["date"].dt.year
    sample["month"] = sample["date"].dt.month
    sample = sample[sample["date"] >= pd.Timestamp(SCORE_FROM)].reset_index(drop=True)

    # The labels are attached to the PERSISTED sample, not only to the frame
    # each target is scored on. Without them the sample is scoreable but not
    # re-fittable: anything downstream - a weight fit, a feature-set change,
    # a new metric - has to re-fetch and re-join Storm Events to recover the
    # outcome, and will do it slightly differently. One target's month filter
    # stays a scoring-time concern, since the column itself is month-agnostic.
    for target in TARGETS:
        column = f"event__{target.tag}"
        flags = labels[labels["event_type"].isin(target.event_types)]
        flags = flags.assign(**{column: True})[
            ["fips", "date", column]
        ].drop_duplicates(["fips", "date"])
        sample = sample.merge(flags, on=["fips", "date"], how="left")
        sample[column] = sample[column].fillna(value=False).astype(bool)

    tables = []
    for target in TARGETS:
        column = f"event__{target.tag}"
        part = sample[sample["month"].isin(target.months)]
        if part[column].sum() == 0:
            print(f"  {target.label}: no events in the sample; not scored")
            continue
        tables.append(score_target(part, target))

    scores = pd.concat(tables, ignore_index=True)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    sample.to_parquet(OUTPUT / "sample.parquet", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "states": list(STATES), "counties": len(counties),
        "start": str(START), "end": str(END), "score_from": str(SCORE_FROM),
        "targets": {t.key: list(t.event_types) for t in TARGETS},
        "proxy_notes": {t.key: t.proxy_note for t in TARGETS if t.proxy_note},
    }, indent=2))

    print(f"\n{'hazard':10s} {'predictor':34s} {'AUC':>6} {'AP':>7} "
          f"{'AUCyr':>7} {'AUCst':>7} {'events':>7}")
    for hazard, part in scores.groupby("hazard", sort=False):
        for _, r in part.sort_values("auc_pooled", ascending=False).iterrows():
            mark = "  (baseline)" if r.is_baseline else ""
            print(f"{hazard:10s} {r.predictor:34s} {r.auc_pooled:6.3f} "
                  f"{r.ap_pooled:7.4f} {r.auc_by_year_mean:7.3f} "
                  f"{r.auc_by_state_mean:7.3f} {r.events:7d}{mark}")
    print(f"\nwritten: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
