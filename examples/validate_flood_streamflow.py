"""Flood support against observed USGS streamflow.

The flood model has been scored once before, against NOAA Storm Events flood
reports, where it essentially tied a raw precipitation baseline (AUC 0.885
against 0.895). That result is hard to interpret, because a Storm Events flood
record is a *human report*: a populated county generates reports that an empty
one does not for the same rainfall, so the label is partly a map of where people
live. A stream gauge has no such bias. It measures the basin's hydrologic
response every day whether or not anyone noticed.

The target is each gauge's own high-flow exceedance - a day above that gauge's
95th percentile - so basin size drops out of the question entirely. Verified on
Rhode Island: the per-gauge positive rate lands between 0.049 and 0.052 across
31 gauges spanning 8 to 53 square miles of drainage, which is what tells you the
label is measuring "this basin is running high" rather than "this is a big
river".

Two things are measured that an AUC alone would miss:

**Lag.** Rainfall becomes runoff with a delay set by basin size and routing. A
same-day comparison is a guess about that delay, so the score is computed at
several lags and all of them are reported. If skill peaks at a lag, the model is
predicting the weather correctly and the basin is simply slower than a day.

**Whether the model beats raw precipitation.** The flood index composes slope,
soil group, antecedent wetness and routing on top of rainfall. If it cannot beat
the rainfall it is built from, those additions are not earning their place.

Usage::

    python examples/validate_flood_streamflow.py [--states RI,MA] [--year 2019]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import h3

from hazard_platform.orchestration.state_bbox import StateBBox
from hazard_platform.sources import streamflow as SF
from hazard_platform.sources.base import ReadRequest
from hazard_platform.sources.cache import SourceCache
from hazard_platform.sources.gridmet import GridMETReader
from hazard_platform.validation.metrics import average_precision, roc_auc

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "flood_streamflow_validation"
CACHE = Path(__file__).parent / "demo_outputs" / "cache" / "validation"

DEFAULT_STATES = ("RI", "MA", "GA", "AL", "OK")

#: Lags in days between the predictor and the gauge response.
LAGS = (0, 1, 2, 3)

#: Side of the met box fetched around each gauge, degrees. Matched to the
#: drought harness. A per-gauge micro box rather than a state-wide read: a
#: full-state gridMET year is hundreds of megabytes per state and nine
#: variables of it were 510 MB before the first state finished, all to use the
#: thirty-odd cells that actually hold a gauge.
MICRO_BBOX_DEG = 0.10

#: Predictors to score, model first.
PREDICTORS = ("flood__flood_hazard_index", "precipitation", "antecedent_7d")


@dataclass
class Paired:
    """Gauge-days with both a model score and an observed high-flow label."""

    frame: pd.DataFrame
    gauges: int


def _gauge_bbox(gauge: SF.Gauge) -> StateBBox:
    """A micro box around one gauge, for the gridMET reader."""
    half = MICRO_BBOX_DEG / 2.0
    return StateBBox(
        gauge.site_no, gauge.name[:40], gauge.state,
        gauge.lon - half, gauge.lat - half,
        gauge.lon + half, gauge.lat + half, 1.0,
    )


def fetch_gauge_met(
    gauge: SF.Gauge, year: int, cache: SourceCache,
) -> pd.DataFrame | None:
    """Daily met for the single gridMET cell nearest ``gauge``.

    The box is a few cells across, so the nearest one is picked rather than
    averaged: averaging a gauge's own cell with its neighbours would smooth
    exactly the local rainfall the basin responded to.
    """
    met = GridMETReader(cache=cache).read(
        ReadRequest(
            state=_gauge_bbox(gauge),
            start=datetime.date(year, 1, 1), end=datetime.date(year, 12, 31),
        ),
    )
    if met.empty:
        return None
    points = met[["centroid_lat", "centroid_lon"]].drop_duplicates()
    lat = points["centroid_lat"].to_numpy(dtype=np.float64)
    lon = points["centroid_lon"].to_numpy(dtype=np.float64)
    i = int(np.argmin((lat - gauge.lat) ** 2 + (lon - gauge.lon) ** 2))
    chosen = met[
        (met["centroid_lat"] == lat[i]) & (met["centroid_lon"] == lon[i])
    ].copy()
    if chosen.empty:
        return None
    # One synthetic cell id per GAUGE, not per gridMET cell: two nearby gauges
    # can share a cell, and they must stay distinct rows so each keeps its own
    # discharge record.
    chosen["h3_index_res9"] = h3.latlng_to_cell(
        float(lat[i]), float(lon[i]), 9,
    )
    chosen["site_no"] = gauge.site_no
    chosen["gauge_state"] = gauge.state
    chosen["drain_area_sqmi"] = gauge.drain_area_sqmi
    return chosen


def build(
    states: list[str], year: int, workers: int, per_state: int = 0,
) -> pd.DataFrame:
    """Flood index and labels for every small-basin gauge across ``states``."""
    import generate_all_hazards as G

    from hazard_platform.config.loader import load_domain_config

    cache = SourceCache(root=CACHE / "gridmet")
    gauges: list[SF.Gauge] = []
    labels: list[pd.DataFrame] = []
    for state in states:
        found = SF.fetch_gauges(state, cache_dir=CACHE)
        if not found:
            continue
        discharge = SF.fetch_daily_discharge(
            state, f"{year}-01-01", f"{year}-12-31", cache_dir=CACHE,
        )
        flagged = SF.high_flow_labels(discharge)
        if flagged.empty:
            continue
        keep = set(flagged["site_no"])
        usable = [g for g in found if g.site_no in keep]
        if per_state and len(usable) > per_state:
            # Spread the retained gauges across the drainage-area range rather
            # than taking the first N: NWIS returns sites in station-number
            # order, which is geographic, so a head slice is one corner of the
            # state and one end of the basin-size distribution.
            usable.sort(key=lambda g: g.drain_area_sqmi)
            picked = np.linspace(0, len(usable) - 1, per_state).astype(int)
            usable = [usable[i] for i in dict.fromkeys(picked)]
        gauges += usable
        labels.append(flagged[flagged["site_no"].isin({g.site_no for g in usable})])
    if not gauges:
        return pd.DataFrame()
    label_frame = pd.concat(labels, ignore_index=True)
    label_frame["date"] = pd.to_datetime(label_frame["date"])
    logger.info("%d gauges across %d states", len(gauges), len(states))

    parts: list[pd.DataFrame] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_gauge_met, g, year, cache): g for g in gauges
        }
        for i, future in enumerate(cf.as_completed(futures), start=1):
            gauge = futures[future]
            try:
                part = future.result()
            except Exception as exc:
                logger.warning("%s met failed: %s: %s", gauge.site_no,
                               type(exc).__name__, exc)
                continue
            if part is not None:
                parts.append(part)
            if i % 25 == 0 or i == len(gauges):
                logger.info("  %d/%d gauges fetched", i, len(gauges))
    if not parts:
        return pd.DataFrame()

    met = pd.concat(parts, ignore_index=True)
    met["timestamp"] = pd.to_datetime(met["date"])

    # Keyed on the real H3 cell, not on the gauge. Two gauges inside one 4 km
    # gridMET cell genuinely get the same model score - the model has no finer
    # information - so they are modelled once and joined back to both. Keying
    # on site_no instead would be a lie about resolution, and also breaks every
    # downstream consumer that parses the column as an H3 index.
    site_to_cell = met[["site_no", "h3_index_res9", "gauge_state"]].drop_duplicates(
        "site_no",
    )
    met_cells = met.drop(columns=["site_no", "gauge_state", "drain_area_sqmi"])
    met_cells = met_cells.drop_duplicates(["h3_index_res9", "date"])

    cells = met_cells[[
        "h3_index_res9", "centroid_lat", "centroid_lon",
    ]].drop_duplicates("h3_index_res9").reset_index(drop=True)
    cells["grid_cell_id"] = [f"c{i}" for i in range(len(cells))]
    cells["h3_res7"] = [h3.cell_to_parent(c, 7) for c in cells["h3_index_res9"]]
    cells["h3_res8"] = [h3.cell_to_parent(c, 8) for c in cells["h3_index_res9"]]
    logger.info(
        "%d gauges map onto %d distinct gridMET cells", len(site_to_cell),
        len(cells),
    )

    ctx = G.RunContext(
        grid=cells, met=met_cells, domain=load_domain_config(G.DOMAIN_CONFIG),
        start=datetime.date(year, 1, 1), end=datetime.date(year, 12, 31),
    )
    runner = {spec.key: spec.runner for spec in G.HAZARDS}["flood"]
    logger.info("flood over %d cells...", len(cells))
    gold = runner(ctx)
    gold["date"] = pd.to_datetime(gold["date"])

    model = gold.groupby(["h3_index_res9", "date"])[
        "flood_hazard_index"
    ].mean().reset_index().rename(
        columns={"flood_hazard_index": "flood__flood_hazard_index"},
    )
    weather = met_cells.groupby(["h3_index_res9", "date"]).agg(
        precipitation=("precipitation_mm", "mean"),
    ).reset_index()
    weather["date"] = pd.to_datetime(weather["date"])
    weather = weather.sort_values(["h3_index_res9", "date"])
    weather["antecedent_7d"] = weather.groupby("h3_index_res9")[
        "precipitation"
    ].transform(lambda s: s.rolling(7, min_periods=1).sum())

    scored = model.merge(weather, on=["h3_index_res9", "date"], how="inner")
    # Cell-level scores fan back out to every gauge sitting on that cell.
    scored = site_to_cell.merge(scored, on="h3_index_res9", how="inner")
    out = scored.merge(
        label_frame[["site_no", "date", "discharge_cfs", "high_flow"]],
        on=["site_no", "date"], how="inner",
    ).rename(columns={"gauge_state": "state"})
    logger.info("%d gauge-days over %d gauges", len(out),
                out["site_no"].nunique())
    return out


def score(paired: Paired) -> pd.DataFrame:
    """AUC and AP per predictor per lag, plus a per-gauge mean AUC.

    Two aggregations, deliberately. The pooled score answers "does a high value
    anywhere mean high flow somewhere", while the per-gauge mean answers "does a
    high value AT THIS GAUGE mean high flow at this gauge" - which is the
    question an operator has, and the stricter one, because it cannot be
    answered by learning which basins are wet.
    """
    frame = paired.frame
    rows = []
    for lag in LAGS:
        shifted = frame.sort_values(["site_no", "date"]).copy()
        # The LABEL moves forward: predictors on day t against the response on
        # day t + lag.
        shifted["y"] = shifted.groupby("site_no")["high_flow"].shift(-lag)
        usable = shifted[shifted["y"].notna()]
        y = usable["y"].to_numpy(dtype=bool)
        if y.sum() == 0:
            continue
        for name in PREDICTORS:
            if name not in usable.columns:
                continue
            values = usable[name].to_numpy(dtype=np.float64)
            per_gauge = []
            for _, group in usable.groupby("site_no"):
                gy = group["y"].to_numpy(dtype=bool)
                if gy.sum() == 0 or gy.all():
                    continue
                per_gauge.append(
                    roc_auc(gy, group[name].to_numpy(dtype=np.float64)),
                )
            rows.append({
                "lag_days": lag, "predictor": name,
                "auc_pooled": roc_auc(y, values),
                "ap_pooled": average_precision(y, values),
                "auc_per_gauge_mean": (
                    float(np.mean(per_gauge)) if per_gauge else float("nan")
                ),
                "gauges_scored": len(per_gauge),
                "events": int(y.sum()), "rows": len(y),
                "is_model": not name.startswith(("precipitation", "antecedent")),
            })
    return pd.DataFrame(rows)


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", default=",".join(DEFAULT_STATES))
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--gauges-per-state", type=int, default=40,
        help="0 for every gauge; otherwise sampled across basin size",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("py4j", "pyspark", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    states = [s.strip().upper() for s in args.states.split(",") if s.strip()]
    frame = build(states, args.year, args.workers, args.gauges_per_state)
    if frame.empty:
        print("no gauge produced paired data")
        return 1
    paired = Paired(frame=frame, gauges=frame["site_no"].nunique())
    scores = score(paired)

    print(f"\n{'=' * 78}")
    print(f"flood support vs USGS high-flow exceedance, {args.year}, "
          f"{paired.frame['site_no'].nunique()} gauges, "
          f"{len(paired.frame):,} gauge-days")
    print("=" * 78)
    print(f"  {'lag':>4}{'predictor':>32}{'AUC':>8}{'AP':>9}"
          f"{'AUC/gauge':>11}{'gauges':>8}")
    for lag in LAGS:
        part = scores[scores["lag_days"] == lag]
        for _, row in part.iterrows():
            flag = "" if row["is_model"] else "  (baseline)"
            print(f"  {int(row['lag_days']):>4}{row['predictor']:>32}"
                  f"{row['auc_pooled']:>8.3f}{row['ap_pooled']:>9.4f}"
                  f"{row['auc_per_gauge_mean']:>11.3f}"
                  f"{int(row['gauges_scored']):>8}{flag}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    paired.frame.to_parquet(OUTPUT / "gauge_days.parquet", index=False)
    print(f"\nwritten: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
