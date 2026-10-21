r"""How far is each hazard from the OPERATIONAL frontier, not from a baseline?

Every external dataset in this platform has been used as a LABEL - USDM,
USGS discharge, NADP, HURDAT2, ASOS, Storm Events. None has ever been used
as a RIVAL. So the bar every composite has been measured against is
``precipitation``, ``cold_and_wet``, ``wind_speed_max``: baselines anyone
could write in an afternoon. "Beats a two-line baseline" and "competitive
with the state of the art" are different claims separated by the whole
literature, and only the first has ever been tested here.

This runs the second test. For each hazard with an operational counterpart
it scores, on ONE footprint and with the same paired cluster bootstrap used
everywhere else:

    the hazard's composite      - what this platform ships
    the trivial baseline        - the bar it has always faced
    the OPERATIONAL product     - the frontier

=========  ====================================  ==============================
hazard     operational rival                     why it is the right comparator
=========  ====================================  ==============================
snow       SNODAS solid precipitation, 1 km      NOHRSC's operational snow
                                                 analysis - the same quantity
flood      NWM v2.1 channel streamflow, hourly   NOAA's operational streamflow
                                                 model, matched at the SAME
                                                 gauges via its ``gage_id``
wind       HRRR 10 m hourly maximum wind, 3 km   the operational
                                                 convective-scale model
=========  ====================================  ==============================

Three things this design is careful about
-----------------------------------------
**One footprint.** Rows missing any predictor are dropped once, before
scoring, so the composite and the operational product are judged on
identical county-days. Scoring them on different rows reports a difference
in COVERAGE as a difference in skill.

**The rival is not the label.** An operational product used as a predictor
must be scored against the same outcome as the model, never against itself.
SNODAS snowfall predicts Storm Events snow reports; it is not the snow
label.

**A loss to the frontier is the expected result and is reported plainly.**
An operational model assimilates observations this platform does not read -
station reports, radar, satellite - so beating one would be surprising. The
useful number is the SIZE of the gap: a composite 0.02 behind HRRR is in a
different situation from one 0.25 behind, and neither is visible while the
only rival is a rainfall sum.

Usage::

    python examples/validate_against_operational.py [--draws 2000]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from hazard_platform.validation.power import (
    clusters_needed,
    paired_auc_difference,
)

DEMO = Path(__file__).parent / "demo_outputs"


@dataclass(frozen=True)
class Arena:
    """One hazard, its label, and the three predictors to compare."""

    hazard: str
    label_col: str
    composite: str
    baseline: str
    baseline_name: str
    #: Artefact holding the operational product, and its value column.
    rival_source: str
    rival_col: str
    rival_name: str
    #: How the rival joins the sample.
    join_on: tuple[str, ...] = ("fips", "date")
    rival_keys: tuple[str, ...] = ("point_id", "date")
    cluster_col: str = "fips"
    months: tuple[int, ...] | None = None
    note: str = ""


ARENAS: tuple[Arena, ...] = (
    Arena(
        "snow", "event__snow", "snow__snow_hazard_index",
        "cold_and_wet", "cold_and_wet",
        "snow_validation/snodas_points.parquet",
        "solid_precipitation_mm", "SNODAS snowfall (operational)",
        months=(11, 12, 1, 2, 3),
        note="snow's composite already loses to cold_and_wet by 0.1479 with "
             "an interval excluding zero; this asks where the frontier is",
    ),
    Arena(
        "wind", "event__wind", "wind__hazard_index",
        "wind_speed_max", "gridMET wind_speed_max",
        "wind_validation/hrrr_daily_peak.parquet",
        "hrrr_daily_peak_ms", "HRRR 10m max wind (operational)",
        note="wind vs its baseline is unresolved at -0.0254; HRRR at 3 km "
             "resolves gusts a 4 km daily analysis cannot",
    ),
)


def _load_sample() -> pd.DataFrame:
    """The committed storm-events footprint."""
    frame = pd.read_parquet(DEMO / "storm_events_validation" / "sample.parquet")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["fips"] = frame["fips"].astype(str).str.zfill(5)
    return frame


def run_arena(
    sample: pd.DataFrame, arena: Arena, draws: int,
) -> list[dict]:
    """Score composite, baseline and operational rival on one footprint."""
    path = DEMO / arena.rival_source
    if not path.exists():
        print(f"{arena.hazard}: no operational artefact at "
              f"{arena.rival_source}; SKIPPED")
        return []
    rival = pd.read_parquet(path)
    rival = rival.rename(columns=dict(zip(
        arena.rival_keys, arena.join_on, strict=True,
    )))
    rival[arena.join_on[0]] = rival[arena.join_on[0]].astype(str).str.zfill(5)
    rival["date"] = pd.to_datetime(rival["date"])

    frame = sample.merge(
        rival[[*arena.join_on, arena.rival_col]],
        on=list(arena.join_on), how="inner",
    )
    if arena.months is not None:
        frame = frame[frame["date"].dt.month.isin(arena.months)]
    needed = [arena.label_col, arena.composite, arena.baseline,
              arena.rival_col, arena.cluster_col]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        print(f"{arena.hazard}: merged frame lacks {missing}; SKIPPED")
        return []
    before = len(frame)
    # ONE footprint for all three predictors. Dropping per-predictor would
    # let the rival be scored on easier rows than the composite.
    frame = frame.dropna(subset=[arena.composite, arena.baseline,
                                 arena.rival_col])
    events = int(frame[arena.label_col].sum())
    print(f"\n{'=' * 76}\n{arena.hazard.upper()} vs {arena.rival_name}")
    if arena.note:
        print(f"  {arena.note}")
    print(f"  footprint {len(frame):,} county-days "
          f"(dropped {before - len(frame):,} incomplete), "
          f"{frame[arena.cluster_col].nunique()} counties, {events} events")
    if events < 20:
        print("  TOO FEW EVENTS on this footprint to score; SKIPPED")
        return []

    contenders = {
        "composite": arena.composite,
        arena.baseline_name: arena.baseline,
        arena.rival_name: arena.rival_col,
    }
    from hazard_platform.validation.metrics import roc_auc

    y = frame[arena.label_col].to_numpy()
    aucs = {
        name: roc_auc(y, frame[col].to_numpy(float))
        for name, col in contenders.items()
    }
    print(f"\n  {'predictor':38s} {'AUC':>7s}")
    for name, value in sorted(aucs.items(), key=lambda kv: -kv[1]):
        print(f"  {name:38s} {value:7.4f}")

    # BOTH statistics, because they can disagree in SIGN and the
    # disagreement is itself information. Flood proved it on real data: its
    # composite is ahead of a rainfall sum per gauge and behind it pooled,
    # so reporting one silently would have settled a question the data does
    # not settle. Pooled asks "is this day hazardous anywhere"; per-cluster
    # asks "is this a bad day FOR THIS COUNTY" and cannot be earned by
    # learning which counties are habitually snowy.
    rows = []
    for statistic in ("per_cluster", "pooled"):
        print(f"\n  --- {statistic} statistic ---")
        for rival_name, rival_column in (
            (arena.rival_name, arena.rival_col),
            (arena.baseline_name, arena.baseline),
        ):
            result = paired_auc_difference(
                y, frame[arena.composite].to_numpy(float),
                frame[rival_column].to_numpy(float),
                frame[arena.cluster_col].to_numpy(),
                statistic=statistic, draws=draws,
            )
            need = clusters_needed(result)
            print(f"  composite ({result.auc_model:.4f}) vs {rival_name} "
                  f"({result.auc_rival:.4f}):")
            print(f"    {result.verdict}")
            if need:
                print(f"    would need ~{need} counties to resolve "
                      f"(has {result.clusters})")
            rows.append({
                "hazard": arena.hazard, "label": arena.label_col,
                "statistic": statistic, "rival": rival_name,
                "rival_is_operational": rival_column == arena.rival_col,
                "auc_composite": result.auc_model,
                "auc_rival": result.auc_rival,
                "delta": result.delta, "ci_low": result.ci_low,
                "ci_high": result.ci_high, "clusters": result.clusters,
                "resolved": result.resolved, "clusters_needed": need,
                "events": events, "rows": len(frame),
            })

    # And the scale the two-line baseline was hiding: how far is the
    # BASELINE itself from the operational product? Without this the
    # composite's distance from the frontier has nothing to be read
    # against.
    for statistic in ("per_cluster", "pooled"):
        gap = paired_auc_difference(
            y, frame[arena.baseline].to_numpy(float),
            frame[arena.rival_col].to_numpy(float),
            frame[arena.cluster_col].to_numpy(),
            statistic=statistic, draws=draws,
        )
        print(f"\n  for scale ({statistic}) - {arena.baseline_name} vs "
              f"{arena.rival_name}:\n    {gap.verdict}")
        rows.append({
            "hazard": arena.hazard, "label": arena.label_col,
            "statistic": statistic,
            "rival": f"{arena.baseline_name} vs {arena.rival_name}",
            "rival_is_operational": True,
            "auc_composite": gap.auc_model, "auc_rival": gap.auc_rival,
            "delta": gap.delta, "ci_low": gap.ci_low, "ci_high": gap.ci_high,
            "clusters": gap.clusters, "resolved": gap.resolved,
            "clusters_needed": clusters_needed(gap),
            "events": events, "rows": len(frame),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    """Score every hazard that has an operational counterpart available."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)

    sample = _load_sample()
    print(f"storm-events footprint: {len(sample):,} county-days, "
          f"{sample['fips'].nunique()} counties")
    rows: list[dict] = []
    for arena in ARENAS:
        rows.extend(run_arena(sample, arena, args.draws))
    if not rows:
        print("\nno operational artefact available yet; nothing scored")
        return 1
    table = pd.DataFrame(rows)
    out = DEMO / "operational_validation"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "scores.csv", index=False)
    print(f"\n{'=' * 76}\nwrote {out / 'scores.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
