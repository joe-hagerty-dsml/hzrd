r"""Can this sample tell each composite from its best rival? Paired, clustered.

Every harness here reports the across-fold SPREAD of each predictor's AUC,
and reading a margin against that spread is too conservative in a specific
way: the spread of one predictor includes all the variation it SHARES with
its rival. A dry year is dry for both; a wet county is wet for both. That
common part cancels in the difference and should not be charged against it.

Read against fold spreads, this platform's results looked like: drought's
win marginal, and most losses ambiguous. Both readings were wrong, and in
opposite directions. Measured as a PAIRED difference with a cluster
bootstrap:

    comparison                            dAUC            95% CI   verdict
    drought vs antecedent_precip_90d    +0.0697  [+0.0080,+0.1329]  RESOLVED
    snow vs cold_and_wet                -0.1479  [-0.1878,-0.1086]  RESOLVED
    thermal_cold vs -temperature_min    -0.1006  [-0.1539,-0.0397]  RESOLVED
    soil vs precipitation               -0.0916  [-0.1338,-0.0488]  RESOLVED
    thermal_heat vs temperature_max     -0.0900  [-0.1179,-0.0617]  RESOLVED
    wind vs wind_speed_max              -0.0254  [-0.0543,+0.0006]  unresolved
    flood vs liquid_precipitation       -0.0208  [-0.0463,+0.0087]  unresolved

So drought genuinely beats its baseline, four composites genuinely lose, and
only two comparisons are beyond this sample - needing roughly 218 and 324
counties against the 95 available. In both of those the point estimate is
NEGATIVE, so more data would most likely confirm a loss rather than rescue a
win; that is worth saying before anyone reads "unresolved" as "promising".

Drought's honest limit is elsewhere. It resolves ahead of every trivial
baseline and is UNRESOLVED against one of its own components,
``drought_anomaly`` (+0.0251, [-0.0123, +0.0655], ~246 counties needed).
The repo's stated bar counts components, so that is the open question for
the one composite that passes.

The resampling unit is the COUNTY, not the row. County-days within a county
are not independent - a county that floods tends to flood for a week - and
resampling rows would treat 312,360 of them as 312,360 independent
observations, returning an interval several times too narrow. That is the
error that makes a marginal result look decisive.

This generalises what ``validate_tropical_cyclone.py`` already did: it was
the only harness here that bootstrapped an interval on a difference instead
of quoting a spread, and it reached the right verdict because of it.

Usage::

    python examples/measure_resolution.py [--draws 2000]

Writes ``resolution.csv`` into each hazard's validation directory, which
``validation.tiers`` reads in preference to a fold spread.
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
class Comparison:
    """One composite against one rival, on one label."""

    hazard: str
    sample: str
    label_col: str
    model_col: str
    rival_col: str
    rival_name: str
    cluster_col: str = "fips"
    #: Set when the rival is one of the model's own terms rather than a
    #: trivial baseline. The repo's bar counts both, and the distinction
    #: changes what a loss means.
    rival_is_own_component: bool = False


COMPARISONS: tuple[Comparison, ...] = (
    Comparison("drought", "drought_validation/sample.parquet", "onset",
               "drought_hazard_index", "neg_antecedent_precipitation_90d",
               "antecedent_precip_90d"),
    Comparison("drought", "drought_validation/sample.parquet", "onset",
               "drought_hazard_index", "drought_anomaly", "drought_anomaly",
               rival_is_own_component=True),
    Comparison("wind", "storm_events_validation/sample.parquet",
               "event__wind", "wind__hazard_index", "wind_speed_max",
               "wind_speed_max"),
    Comparison("snow", "storm_events_validation/sample.parquet",
               "event__snow", "snow__snow_hazard_index", "cold_and_wet",
               "cold_and_wet"),
    Comparison("soil", "storm_events_validation/sample.parquet",
               "event__soil", "soil__hazard_index", "precipitation",
               "precipitation"),
    Comparison("flood", "storm_events_validation/sample.parquet",
               "event__flood", "flood__flood_hazard_index",
               "flood__liquid_precipitation_mm", "liquid_precipitation_mm",
               rival_is_own_component=True),
    Comparison("thermal", "storm_events_validation/sample.parquet",
               "event__thermal_heat", "thermal__thermal_hazard_index",
               "temperature_max_c", "temperature_max_c"),
    Comparison("thermal", "storm_events_validation/sample.parquet",
               "event__thermal_cold", "thermal__thermal_hazard_index",
               "neg_temperature_min_c", "neg_temperature_min_c"),
)


def main(argv: list[str] | None = None) -> int:
    """Measure every comparison and write one artefact per hazard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)

    cache: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []
    print(f"{'hazard':10s} {'label':20s} {'rival':26s} {'dAUC':>8s} "
          f"{'95% CI':>20s} {'clust':>6s}  verdict")
    for comp in COMPARISONS:
        path = DEMO / comp.sample
        if not path.exists():
            print(f"{comp.hazard:10s} no sample at {comp.sample}; skipped")
            continue
        if comp.sample not in cache:
            cache[comp.sample] = pd.read_parquet(path)
        frame = cache[comp.sample]
        needed = [comp.label_col, comp.model_col, comp.rival_col,
                  comp.cluster_col]
        absent = [c for c in needed if c not in frame.columns]
        if absent:
            print(f"{comp.hazard:10s} sample lacks {absent}; skipped")
            continue
        sub = frame.dropna(subset=[comp.model_col, comp.rival_col])
        try:
            result = paired_auc_difference(
                sub[comp.label_col].to_numpy(),
                sub[comp.model_col].to_numpy(float),
                sub[comp.rival_col].to_numpy(float),
                sub[comp.cluster_col].to_numpy(),
                draws=args.draws,
            )
        except ValueError as exc:
            print(f"{comp.hazard:10s} {comp.rival_name:26s} refused: {exc}")
            continue
        need = clusters_needed(result)
        tail = "RESOLVED" if result.resolved else (
            f"unresolved (~{need} clusters)" if need else "unresolved"
        )
        print(f"{comp.hazard:10s} {comp.label_col:20s} "
              f"{comp.rival_name:26s} {result.delta:+8.4f} "
              f"[{result.ci_low:+.4f},{result.ci_high:+.4f}] "
              f"{result.clusters:6d}  {tail}")
        rows.append({
            "hazard": comp.hazard,
            "label": comp.label_col,
            "rival": comp.rival_name,
            "rival_is_own_component": comp.rival_is_own_component,
            "auc_model": result.auc_model,
            "auc_rival": result.auc_rival,
            "delta": result.delta,
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
            "se": result.se,
            "clusters": result.clusters,
            "draws": result.draws,
            "resolved": result.resolved,
            "clusters_needed": need,
        })

    if not rows:
        print("nothing measured")
        return 1
    table = pd.DataFrame(rows)
    for hazard, part in table.groupby("hazard"):
        folder = next(
            (c.sample.split("/")[0] for c in COMPARISONS if c.hazard == hazard),
            None,
        )
        if folder is None:
            continue
        # Each hazard's artefact goes beside its own evidence, so a reader
        # who finds the scores finds the resolution next to them.
        target = DEMO / f"{hazard}_validation"
        target.mkdir(parents=True, exist_ok=True)
        part.to_csv(target / "resolution.csv", index=False)
        print(f"wrote {target / 'resolution.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
