"""Validate the Drought hazard against the US Drought Monitor.

The first validation of any hazard model in this platform against observed
outcomes. Drought goes first because it is the only hazard with a large, free,
labelled ground truth: the USDM publishes a weekly categorical assessment per
county, 2000 to present.

The question and why it is framed this way
------------------------------------------
**Task: D2+ ONSET, not presence.** The USDM is revised each week from the prior
week's map, so drought presence is strongly autocorrelated and "same as last
week" predicts it almost perfectly while saying nothing about physics. Restrict
the sample to county-weeks that were NOT in drought the week before and ask
whether drought began. See ``sources.usdm.onset_labels``.

**Metric: discrimination, not calibration.** The hazard index is a
domain-relative min-max composite, so it is a ranking whose scale shifts between
runs; there is no fixed index-to-probability map to check. ROC-AUC and average
precision are invariant to monotone transforms and so are valid on the index as
produced. Calibration comes only after the normalization references a fixed
climatology.

**Against baselines, always.** A drought index scores well partly by knowing it
is August. The comparison that decides whether the five-term composite earns its
complexity is against (a) climatology, (b) the single best input variable, and
(c) the absolute physical quantities the model already computes. If
``cwd_90d`` alone matches the composite, the composite is decoration.

**Blocked cross-validation.** Random k-fold would inflate everything: in Rhode
Island in 2020 all five counties crossed into D2 within two weeks, so five
events carry about one event of independent information. Folds are held out by
YEAR and by STATE, reported separately, because a model can generalise across
time and not across space.

Design choices that limit what this can show
--------------------------------------------
* One gridMET micro-bbox per county centroid, not the whole county. County-scale
  labels do not need more, and it is what makes 30 counties x 11 years feasible:
  a micro-bbox year is 0.13 MB and 8 s against ~3 MB and 19 s for even a small
  state.
* ``ra_mj_m2_day`` (extraterrestrial radiation, the ceiling on evaporative
  demand) is a per-CELL static in the pipeline, so it cannot vary by season.
  This script at least computes it per county latitude with FAO-56 rather than
  using one constant for the whole country, but the missing seasonal cycle is a
  real limitation and a candidate explanation for regional differences in skill.
* The first two years are burn-in and are not scored: ``cwd_365d`` needs a year
  and the monthly climatology needs several.

Usage::

    python examples/validate_drought_usdm.py [--counties-per-state 3] [--workers 6]
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import datetime
import io
import json
import logging
import math
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import h3
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from hazard_platform.hazards.drought.pipeline import (
    DroughtHazardPipeline,
)
from hazard_platform.orchestration.state_bbox import StateBBox
from hazard_platform.sources import usdm
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.gridmet import GridMETReader
from hazard_platform.validation import metrics as M
from hazard_platform.validation import splits as S

logger = logging.getLogger("validate_drought")

CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"
OUTPUT = Path(__file__).parent / "demo_outputs" / "drought_validation"

GAZETTEER_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "2023_Gazetteer/2023_Gaz_counties_national.zip"
)

#: States chosen to span drought regimes rather than to be convenient: the
#: 2012 Plains drought, the 2012-16 California drought, the 2020 New England
#: drought, the humid Southeast, and the semi-arid northern Rockies. Spatial
#: spread is what gives the leave-one-state-out fold any meaning.
STATES = ("RI", "MA", "KS", "NE", "CA", "GA", "AL", "MT", "CO", "OK")

START = datetime.date(2010, 1, 1)
END = datetime.date(2020, 12, 31)
#: cwd_365d needs a year and the monthly climatology needs several, so the
#: first two years are burn-in. Scoring them would score spin-up artifacts.
SCORE_FROM = datetime.date(2012, 1, 1)

#: A box this size around a county centroid covers a few gridMET 4 km points.
MICRO_BBOX_DEG = 0.10

DROUGHT_LEVEL = "d2"
COVERAGE_PCT = 50.0

#: Predictors to score. The point of testing all of these is to find out
#: whether the composite index beats the absolute quantities it is built from.
PREDICTORS = (
    "drought_hazard_index",
    "drought_percentile",
    "drought_anomaly",
    "cwd_30d",
    "cwd_90d",
    "cwd_180d",
)

#: The five normalized terms the composite index is a weighted sum of. Carried
#: into the sample so the shipped weights can be fitted against outcomes rather
#: than only scored; see examples/fit_drought_weights.py.
COMPONENTS = (
    "component_cwd_medium_n",
    "component_spei_long_n",
    "component_dryness_persistence_n",
    "component_chronic_n",
    "component_shrink_swell_n",
)

#: Baselines. `neg_precip_90d` is the single-variable test: dryness alone.
BASELINES = ("neg_antecedent_precipitation_90d", "month_climatology")


@dataclass(frozen=True)
class County:
    """One county: its FIPS, name, state and centroid."""

    fips: str
    name: str
    state: str
    lat: float
    lon: float

    @property
    def bbox(self) -> StateBBox:
        """A micro bounding box around the centroid, for the gridMET reader."""
        half = MICRO_BBOX_DEG / 2.0
        return StateBBox(
            self.fips, self.name, self.fips[:2],
            self.lon - half, self.lat - half, self.lon + half, self.lat + half, 1.0,
        )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def county_centroids() -> pd.DataFrame:
    """Census 2023 gazetteer county centroids, cached."""
    cache = CACHE / "gaz_counties_2023.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"fips": str})
    with urllib.request.urlopen(GAZETTEER_URL, timeout=180) as response:
        payload = response.read()
    archive = zipfile.ZipFile(io.BytesIO(payload))
    text = archive.read(archive.namelist()[0]).decode("latin-1")
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    frame = pd.DataFrame([
        {
            "fips": r["GEOID"].strip(), "name": r["NAME"].strip(),
            "state": r["USPS"].strip(),
            "lat": float(r["INTPTLAT"].strip()),
            "lon": float(r[next(k for k in r if k.strip() == "INTPTLONG")].strip()),
            "land_sqmi": float(r["ALAND_SQMI"].strip() or 0.0),
        }
        for r in rows
    ])
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    return frame


def select_counties(per_state: int) -> list[County]:
    """Pick counties spread across each state by longitude.

    Spread matters: three adjacent counties would be one sample with three
    labels on it. Sorting by longitude and taking evenly-spaced picks is a
    crude but effective way to avoid that.
    """
    frame = county_centroids()
    chosen: list[County] = []
    for state in STATES:
        pool = frame[frame["state"] == state].sort_values("lon").reset_index(drop=True)
        if pool.empty:
            logger.warning("no counties found for %s", state)
            continue
        take = min(per_state, len(pool))
        idx = np.linspace(0, len(pool) - 1, take).round().astype(int)
        for i in dict.fromkeys(idx):          # dedupe, preserve order
            row = pool.loc[i]
            chosen.append(County(str(row.fips).zfill(5), row["name"], state,
                                 float(row.lat), float(row.lon)))
    return chosen


def fao56_annual_mean_ra(latitude_deg: float) -> float:
    """Annual-mean extraterrestrial radiation, MJ m-2 day-1 (FAO-56 eq. 21).

    The pipeline takes Ra as a per-cell static, so a seasonal cycle cannot be
    injected. Using the latitude-correct annual mean is still markedly better
    than one constant for the whole country: Ra's annual mean runs about
    31 MJ m-2 d-1 at 25 N against about 23 at 48 N, a 35 % spread across the
    states sampled here, and it sets the ceiling on evaporative demand.
    """
    phi = math.radians(latitude_deg)
    total = 0.0
    for doy in range(1, 366):
        dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
        decl = 0.409 * math.sin(2.0 * math.pi * doy / 365.0 - 1.39)
        arg = max(-1.0, min(1.0, -math.tan(phi) * math.tan(decl)))
        ws = math.acos(arg)
        total += (
            (24.0 * 60.0 / math.pi) * 0.0820 * dr
            * (ws * math.sin(phi) * math.sin(decl)
               + math.cos(phi) * math.cos(decl) * math.sin(ws))
        )
    return total / 365.0


def fetch_met(county: County, reader: GridMETReader) -> pd.DataFrame:
    """GridMET for one county's micro-bbox over the whole period."""
    return reader.read(ReadRequest(state=county.bbox, start=START, end=END))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def run_drought(county: County, met: pd.DataFrame) -> pd.DataFrame:
    """Daily drought gold for one county's cells.

    The reader returns raw gridMET 4 km points with no hex index -
    ``state_runner`` does that join separately against a canonical grid. Here
    each gridMET cell simply becomes its own H3 cell, keyed off its centroid: a
    res-9 cell is ~174 m against gridMET's 4 km, so the mapping is one-to-one
    and no apportionment is needed. County-scale labels do not need finer.
    """
    met = met.copy()
    points = met[["centroid_lat", "centroid_lon"]].drop_duplicates().reset_index(drop=True)
    points["h3_index_res9"] = [
        h3.latlng_to_cell(float(la), float(lo), 9)
        for la, lo in zip(points["centroid_lat"], points["centroid_lon"], strict=True)
    ]
    met = met.merge(points, on=["centroid_lat", "centroid_lon"], how="left")
    support = points.copy()
    support["clay_fraction"] = 0.20      # see the module docstring
    support["ra_mj_m2_day"] = fao56_annual_mean_ra(county.lat)
    gold = DroughtHazardPipeline().run(met, support)
    gold["fips"] = county.fips
    gold["state"] = county.state
    return gold


def to_usdm_weeks(gold: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily gold onto each USDM week, with NO look-ahead.

    For a week whose assessment date is ``D``, predictors are the mean over the
    seven days ending at ``D`` - the weather the assessors themselves had.
    Averaging the week *containing* D would leak days after the cutoff.
    """
    gold = gold.copy()
    gold["date"] = pd.to_datetime(gold["date"])
    numeric = [
        c for c in (*PREDICTORS, *COMPONENTS, "antecedent_precipitation_90d")
        if c in gold
    ]
    daily = gold.groupby("date")[numeric].mean().sort_index()

    rows = []
    for map_date in labels["map_date"].unique():
        end = pd.Timestamp(map_date)
        window = daily.loc[(daily.index > end - pd.Timedelta(days=7))
                           & (daily.index <= end)]
        if window.empty:
            continue
        record = {"map_date": end, "days_in_window": len(window)}
        record.update(window.mean().to_dict())
        rows.append(record)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def add_baselines(sample: pd.DataFrame) -> pd.DataFrame:
    """Baselines the composite has to beat to be worth its complexity."""
    out = sample.copy()
    if "antecedent_precipitation_90d" in out:
        # Dryness alone, sign-flipped so that higher = more drought-prone.
        out["neg_antecedent_precipitation_90d"] = -out["antecedent_precipitation_90d"]
    # Climatology: the historical onset rate for this calendar month, computed
    # leave-one-year-out so a year never informs its own baseline.
    out["month"] = out["map_date"].dt.month
    rates = []
    for _, row in out.iterrows():
        others = out[(out["month"] == row["month"]) & (out["year"] != row["year"])]
        rates.append(others["onset"].mean() if len(others) else np.nan)
    out["month_climatology"] = rates
    return out


def score(sample: pd.DataFrame) -> pd.DataFrame:
    """Pooled and blocked scores for every predictor and baseline."""
    y = sample["onset"].to_numpy()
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
    """Run the validation end to end and write the score table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counties-per-state", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    counties = select_counties(args.counties_per_state)
    print(f"counties: {len(counties)} across {len(STATES)} states")

    print("USDM labels...")
    truth = usdm.fetch_states(list(STATES), START, END, cache_dir=CACHE)
    labels = usdm.onset_labels(truth, level=DROUGHT_LEVEL, coverage_pct=COVERAGE_PCT)
    wanted = {c.fips for c in counties}
    labels = labels[labels["fips"].isin(wanted)].reset_index(drop=True)
    print(f"  {len(labels)} county-weeks, {int(labels.eligible.sum())} eligible, "
          f"{int(labels.onset.sum())} onsets")

    cache = SourceCache(root=CACHE / "gridmet")

    def one(county: County) -> pd.DataFrame | None:
        try:
            reader = GridMETReader(cache=cache)
            met = fetch_met(county, reader)
            gold = run_drought(county, met)
            county_labels = labels[labels["fips"] == county.fips]
            if county_labels.empty:
                return None
            weekly = to_usdm_weeks(gold, county_labels)
            merged = county_labels.merge(weekly, on="map_date", how="inner")
            merged["state"] = county.state
            return merged
        except Exception as exc:
            logger.warning("%s %s failed: %s: %s", county.state, county.name,
                           type(exc).__name__, exc)
            return None

    print(f"met + drought for {len(counties)} counties ({args.workers} workers)...")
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
    sample["year"] = sample["map_date"].dt.year
    sample = sample[sample["map_date"] >= pd.Timestamp(SCORE_FROM)]
    sample = sample[sample["eligible"]].reset_index(drop=True)
    sample = add_baselines(sample)

    print(f"\nscoring sample: {len(sample)} eligible county-weeks, "
          f"{int(sample.onset.sum())} onsets "
          f"(base rate {sample.onset.mean():.2%}), "
          f"{sample.fips.nunique()} counties, {sample.year.nunique()} years")

    table = score(sample)
    sample.to_parquet(OUTPUT / "sample.parquet", index=False)
    table.to_csv(OUTPUT / "scores.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "states": list(STATES), "counties": len(counties),
        "start": str(START), "end": str(END), "score_from": str(SCORE_FROM),
        "level": DROUGHT_LEVEL, "coverage_pct": COVERAGE_PCT,
        "counties_per_state": args.counties_per_state,
    }, indent=2))

    print(f"\n{'predictor':34s} {'AUC':>6} {'AP':>6} {'AUCyr':>7} {'+-':>5} "
          f"{'AUCst':>7} {'+-':>5}")
    for _, r in table.iterrows():
        mark = "  (baseline)" if r.is_baseline else ""
        print(f"{r.predictor:34s} {r.auc_pooled:6.3f} {r.ap_pooled:6.3f} "
              f"{r.auc_by_year_mean:7.3f} {r.auc_by_year_std:5.3f} "
              f"{r.auc_by_state_mean:7.3f} {r.auc_by_state_std:5.3f}{mark}")
    print(f"\nno-skill AP = base rate = {sample.onset.mean():.3f}")
    print(f"written: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
