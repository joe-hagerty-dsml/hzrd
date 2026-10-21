r"""Flood against the National Water Model, at the same gauges.

The flood hazard reaches validation tier T3 by beating a 7-day rainfall sum
on measured USGS discharge: 0.829 per gauge against 0.740. What that does
NOT establish is whether 0.829 is anywhere near the frontier, because a
rainfall sum is not the frontier - it is a two-line baseline.

NWM is the frontier. It is NOAA's operational streamflow model, it predicts
the quantity this label measures, and its Zarr store carries a ``gage_id``
variable, so the comparison is made AT THE SAME GAUGES rather than by
spatial approximation. 298 of flood's 346 validation gauges are present.

The one methodological point that matters
----------------------------------------
NWM is scored exactly as flood is: against each gauge's OWN 95th percentile
of its own predictor distribution, per gauge, never pooled. Two reasons.

Drainage area has to drop out. NWM streamflow in cubic metres per second is
dominated by basin size - a large basin is always above a small basin's
flow - so a pooled comparison would reward NWM for knowing which gauges are
big, which is not skill at anticipating a high-flow day. Flood's own
harness made the same choice for the same reason.

And the metric has to be identical for both. Scoring NWM in absolute terms
while scoring flood in relative terms would compare two different
questions and hand whichever one got the easier framing a win.

Expect NWM to be ahead. It assimilates observations this platform does not
read, and it is a routed hydrologic model rather than an exposure index. The
useful number is the SIZE of the gap: a composite 0.02 behind NWM is in a
different position from one 0.25 behind, and neither has been visible while
the only rival was a rainfall sum.

Usage::

    python examples/validate_flood_vs_nwm.py [--draws 2000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from hazard_platform.validation import metrics as M
from hazard_platform.validation.power import (
    clusters_needed,
    paired_auc_difference,
)

DEMO = Path(__file__).parent / "demo_outputs" / "flood_streamflow_validation"

#: Flood's own predictors, and NWM alongside them.
PREDICTORS = {
    "flood composite": "flood__flood_hazard_index",
    "7-day rainfall sum": "antecedent_7d",
    "same-day precipitation": "precipitation",
    "NWM streamflow (OPERATIONAL)": "nwm_peak_cms",
}


def per_gauge_auc(frame: pd.DataFrame, column: str, label: str) -> float:
    """Mean AUC across gauges, each scored within itself.

    The per-gauge mean is the stricter statistic: a pooled score can be
    earned by learning which basins are habitually wet rather than when any
    one of them is running high.
    """
    scores = []
    for _, part in frame.groupby("site_no"):
        y = part[label].to_numpy()
        if y.sum() == 0 or y.sum() == len(y):
            continue
        value = M.roc_auc(y, part[column].to_numpy(dtype=float))
        if np.isfinite(value):
            scores.append(value)
    return float(np.mean(scores)) if scores else float("nan")


def main(argv: list[str] | None = None) -> int:
    """Score flood, its baselines and NWM on one footprint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)

    gauge_days = pd.read_parquet(DEMO / "gauge_days.parquet")
    gauge_days["site_no"] = gauge_days["site_no"].astype(str).str.zfill(5)
    gauge_days["date"] = pd.to_datetime(gauge_days["date"])
    nwm = pd.read_parquet(DEMO / "nwm_daily_peak.parquet")
    nwm["site_no"] = nwm["site_no"].astype(str).str.zfill(5)
    nwm["date"] = pd.to_datetime(nwm["date"])

    merged = gauge_days.merge(nwm, on=["site_no", "date"], how="inner")
    # ONE footprint for every predictor. Scoring NWM on gauge-days flood
    # cannot see would report a coverage difference as a skill difference.
    before = len(merged)
    merged = merged.dropna(subset=list(PREDICTORS.values()))
    print(f"gauge-days: {len(gauge_days):,} flood, {len(nwm):,} NWM, "
          f"{before:,} joined, {len(merged):,} complete")
    print(f"gauges: {gauge_days['site_no'].nunique()} flood, "
          f"{merged['site_no'].nunique()} on the shared footprint")
    print(f"high-flow days: {int(merged['high_flow'].sum()):,} "
          f"({merged['high_flow'].mean():.2%})\n")

    print(f"{'predictor':34s} {'per-gauge AUC':>14s} {'pooled':>8s}")
    aucs = {}
    for name, column in PREDICTORS.items():
        per_gauge = per_gauge_auc(merged, column, "high_flow")
        pooled = M.roc_auc(
            merged["high_flow"].to_numpy(),
            merged[column].to_numpy(dtype=float),
        )
        aucs[name] = per_gauge
        print(f"{name:34s} {per_gauge:14.4f} {pooled:8.4f}")

    print(f"\n{'=' * 70}\nPAIRED on the PER-GAUGE statistic, clustered on the gauge")
    print("(per-gauge, not pooled: the two disagree in SIGN here - the "
          "composite\nis ahead of the rainfall sum per gauge and behind it "
          "pooled - and flood's\nown harness chose per-gauge because a "
          "pooled score can be earned by\nlearning which basins are "
          "habitually wet.)")
    y = merged["high_flow"].to_numpy()
    clusters = merged["site_no"].to_numpy()
    rows = []
    for name, column in PREDICTORS.items():
        if column == PREDICTORS["flood composite"]:
            continue
        result = paired_auc_difference(
            y, merged[PREDICTORS["flood composite"]].to_numpy(float),
            merged[column].to_numpy(float), clusters,
            statistic="per_cluster", draws=args.draws,
        )
        need = clusters_needed(result)
        print(f"\ncomposite vs {name}:")
        print(f"  {result.verdict}")
        if need:
            print(f"  would need ~{need} gauges to resolve "
                  f"(has {result.clusters})")
        rows.append({
            "rival": name, "is_operational": "OPERATIONAL" in name,
            "auc_composite_stat": result.auc_model,
            "auc_rival_stat": result.auc_rival,
            "auc_composite_per_gauge": aucs["flood composite"],
            "auc_rival_per_gauge": aucs[name],
            "delta_per_gauge": result.delta,
            "ci_low": result.ci_low, "ci_high": result.ci_high,
            "gauges": result.clusters, "resolved": result.resolved,
            "gauges_needed": need, "events": int(y.sum()),
            "rows": len(merged),
        })

    # The scale the two-line baseline was hiding.
    gap = paired_auc_difference(
        y, merged["antecedent_7d"].to_numpy(float),
        merged["nwm_peak_cms"].to_numpy(float), clusters,
        statistic="per_cluster", draws=args.draws,
    )
    print(f"\nfor scale - 7-day rainfall vs NWM:\n  {gap.verdict}")
    rows.append({
        "rival": "7-day rainfall vs NWM", "is_operational": True,
        "auc_composite_stat": gap.auc_model,
        "auc_rival_stat": gap.auc_rival,
        "auc_composite_per_gauge": aucs["7-day rainfall sum"],
        "auc_rival_per_gauge": aucs["NWM streamflow (OPERATIONAL)"],
        "delta_per_gauge": gap.delta, "ci_low": gap.ci_low,
        "ci_high": gap.ci_high, "gauges": gap.clusters,
        "resolved": gap.resolved, "gauges_needed": clusters_needed(gap),
        "events": int(y.sum()), "rows": len(merged),
    })

    out = DEMO / "nwm_comparison.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
