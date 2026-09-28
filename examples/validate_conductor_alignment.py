"""Validate the hex grid against real transmission-conductor geometry.

Fetches HIFLD transmission lines for a state, clips them to the state
polygon, projects them onto the H3 grid, and reports what that says about the
assumptions the hazard models have been running on.

Two findings this quantifies, both about the same hard-coded constant
``line_bearing_deg = 90.0`` in ``orchestration.state_runner``:

1. **Coverage.** Only a few percent of the canonical hex cells carry any
   transmission conductor, so asset-specific hazards - galloping amplitude,
   sag clearance, aeolian fatigue - have been scoring a conductor that is not
   there for the rest. (HIFLD covers TRANSMISSION only; distribution circuits
   are not in it and do blanket the state, so read this as "no transmission
   line", not "no wires".)

2. **Orientation.** Roughly a fifth of conductor cells run within 15 degrees
   of east-west, and the constant sends two hazards wrong in OPPOSITE
   directions. Under a wind from 270, assuming every line runs 90 makes the
   crosswind identically zero, so galloping becomes structurally impossible
   statewide; while a parallel wind receives only the 0.35 parallel-wind
   cooling floor, so thermal sag is overstated.

Usage::

    .venv/bin/python examples/validate_conductor_alignment.py [--resolution 9]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import shapely.geometry as sg

sys.path.insert(0, str(Path(__file__).parent))

from generate_all_hazards import synthesize_met

from hazard_platform.config.loader import load_domain_config
from hazard_platform.hazards.galloping.pipeline import GallopingHazardPipeline
from hazard_platform.hazards.thermal_sag.pipeline import ThermalSagHazardPipeline
from hazard_platform.sources.transmission import (
    BBox,
    assert_complete,
    conductor_cells,
    fetch_transmission_lines,
)
from hazard_platform.spatial.domain import build_domain_grid

CACHE = Path(__file__).parent / "demo_outputs" / "cache"
RI_BBOX = BBox(-71.95, 41.05, -71.05, 42.05)
STATE_NAME = "Rhode Island"


def load_state_polygon(name: str = STATE_NAME) -> object:
    """The state outline, from the GeoJSON the RI dashboards already cache."""
    path = CACHE / "us-states.geojson"
    if not path.exists():
        raise SystemExit(f"state polygon not cached at {path}")
    states = json.loads(path.read_text())
    match = [
        f for f in states["features"] if f["properties"].get("name") == name
    ]
    if not match:
        raise SystemExit(f"{name} not in {path}")
    return sg.shape(match[0]["geometry"])


def clip_to_state(features: list[dict], polygon: object) -> list[dict]:
    """Keep only the portion of each line inside the state."""
    out = []
    for feat in features:
        clipped = sg.shape(feat["geometry"]).intersection(polygon)
        if not clipped.is_empty:
            out.append({
                "properties": feat["properties"],
                "geometry": sg.mapping(clipped),
            })
    return out


def report_coverage(cells: pd.DataFrame, polygon: object) -> None:
    """How much of the canonical grid actually carries conductor.

    Counted against cells INSIDE the state polygon, not the whole canonical
    grid: that grid covers a bounding box, so roughly two thirds of it is
    ocean and Massachusetts, and comparing against it would flatter the
    result by inflating the denominator.
    """
    grid = build_domain_grid(load_domain_config("configs/domain/rhode_island.yaml"))
    col = next(c for c in grid.columns if c.startswith("h3_index"))
    canonical = {
        c for c in grid[col]
        if polygon.contains(sg.Point(*reversed(h3.cell_to_latlng(c))))
    }
    carrying = set(cells["h3_index"]) & canonical
    print("\n--- coverage ---")
    print(f"  hex cells inside the state   {len(canonical):>8,}")
    print(f"  cells carrying conductor     {len(carrying):>8,}")
    if canonical:
        share = 100.0 * len(carrying) / len(canonical)
        print(f"  share with transmission      {share:>8.1f} %")
        print(f"  share with NONE              {100 - share:>8.1f} %  "
              f"<- asset hazards score an absent conductor")
    length_km = cells["conductor_km"].sum()
    print(f"  conductor length             {length_km:>8.1f} km"
          f"  (conserved across resolutions)")
    overhead_only = int((cells.has_overhead & ~cells.has_underground).sum())
    print(f"  overhead-only cells          {overhead_only:>8,}")
    print(f"  cells touching underground   {int(cells.has_underground.sum()):>8,}")
    junctions = int((cells.bearing_spread_deg > 20).sum())
    print(f"  junction cells (spread>20d)  {junctions:>8,}"
          f"  <- one bearing is not meaningful")


def report_orientation(cells: pd.DataFrame) -> None:
    """Histogram the conductor axis against the constant it replaces."""
    b = cells["line_bearing_deg"].to_numpy()
    print("\n--- orientation vs the hard-coded 90 deg ---")
    hist = np.histogram(b, bins=6, range=(0.0, 180.0))[0]
    for i, n in enumerate(hist):
        lo = i * 30
        bar = "#" * int(40 * n / max(hist.max(), 1))
        print(f"  {lo:3d}-{lo + 29:3d} deg  {n:5d} cells  {bar}")
    within = float(np.mean(np.abs(b - 90.0) <= 15.0) * 100.0)
    print(f"  within 15 deg of 90:  {within:.0f} %")


def report_hazard_effect(cells: pd.DataFrame, n_cells: int, n_days: int) -> None:
    """Run the two orientation-sensitive hazards both ways."""
    sample = (
        cells[cells.has_overhead & ~cells.has_underground]
        .head(n_cells).reset_index(drop=True)
    )
    grid = pd.DataFrame({
        "h3_index_res9": sample.h3_index, "grid_cell_id": sample.h3_index,
        "h3_res7": sample.h3_index.str[:8] + "ffff",
        "h3_res8": sample.h3_index.str[:9] + "fff",
        "centroid_lat": sample.centroid_lat, "centroid_lon": sample.centroid_lon,
    })
    met = synthesize_met(grid, n_days)
    # A westerly wind, the direction that makes the assumption worst: every
    # line assumed to run 90 deg is then exactly parallel to it.
    met["wind_direction_deg"] = 270.0
    ice = met[["h3_index_res9", "date"]].copy()
    ice["cumulative_icing_exposure_3d"] = 2.0

    def support(extra: dict, bearing: object) -> pd.DataFrame:
        s = grid.copy()
        for k, v in extra.items():
            s[k] = v
        s["line_bearing_deg"] = bearing
        return s

    real = sample.line_bearing_deg.to_numpy()
    cases = (
        ("galloping", GallopingHazardPipeline(), "galloping_onset",
         {"span_m": 250.0, "sag_fraction": 0.025, "phase_spacing_m": 4.0,
          "wind_exposure": 0.7}, {"ice_gold_df": ice}),
        ("thermal_sag", ThermalSagHazardPipeline(), "sag_m",
         {"span_m": 250.0, "attachment_height_m": 18.0,
          "design_clearance_m": 7.0, "conductor_diameter_m": 0.028,
          "current_a": 500.0}, {}),
    )
    print(f"\n--- hazard effect, {len(sample)} overhead cells x {n_days} days,"
          f" wind from 270 ---")
    print("  (comparing UNNORMALIZED physics: the composite index is min-max")
    print("   normalized domain-wide, so it is not comparable between runs)")
    for name, pipe, col, extra, kwargs in cases:
        a = pipe.run(met, support(extra, real), **kwargs)
        b = pipe.run(met, support(extra, 90.0), **kwargs)
        key = ["h3_index_res9", "date"]
        merged = a[[*key, col]].merge(
            b[[*key, col]], on=key, suffixes=("_real", "_assumed"),
        )
        delta = merged[f"{col}_real"] - merged[f"{col}_assumed"]
        print(f"\n  {name}.{col}")
        print(f"    real bearings   {merged[f'{col}_real'].mean():.4f}")
        print(f"    assumed 90 deg  {merged[f'{col}_assumed'].mean():.4f}")
        print(f"    mean delta {delta.mean():+.4f} | max |delta| {delta.abs().max():.4f}")


def main(argv: list[str] | None = None) -> int:
    """Fetch, project and report; returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resolution", type=int, default=9)
    ap.add_argument("--sample-cells", type=int, default=300)
    ap.add_argument("--days", type=int, default=60)
    args = ap.parse_args(argv)

    cache = CACHE / "hifld_transmission_ri.geojson"
    print(f"Fetching HIFLD transmission lines (cache: {cache.name})...")
    payload = fetch_transmission_lines(RI_BBOX, cache_path=cache)
    assert_complete(payload)
    print(f"  {len(payload['features'])} segments in the bbox")

    polygon = load_state_polygon()
    clipped = clip_to_state(payload["features"], polygon)
    print(f"  {len(clipped)} segments intersect {STATE_NAME}")

    cells = conductor_cells(clipped, resolution=args.resolution)
    print(f"  {len(cells):,} H3 res-{args.resolution} cells carry conductor")

    report_coverage(cells, polygon)
    report_orientation(cells)
    report_hazard_effect(cells, args.sample_cells, args.days)

    out = CACHE.parent / "conductor_cells_ri.parquet"
    cells.to_parquet(out, index=False)
    print(f"\nconductor layer written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
