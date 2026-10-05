"""Build the per-county terrain frame the terrain fits read.

Separate from ``fit_terrain_v2.py`` because it is the slow half - roughly 20
seconds per county, dominated by depression filling and the sky-view horizon
search on the padded hydrology raster - and because it is cached, so the fit
can be re-run freely once this has run once.

Covers every county appearing in either county-level validation sample
(``drought_validation`` and ``storm_events_validation``), which is 118 counties
across 10 states.

Usage::

    python examples/build_county_terrain.py
    python examples/build_county_terrain.py --surface-px 3 --out other.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from county_terrain import (
    FLOW_PAD_DEG,
    FLOW_PX_M,
    SURFACE_PX_M,
    county_box,
    load_or_build,
)
from validate_drought_usdm import County, county_centroids

from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "terrain_v2"
SAMPLES = (
    "drought_validation/sample.parquet",
    "storm_events_validation/sample.parquet",
)


def county_areas() -> dict[str, float]:
    """``fips`` -> land area in square miles, from the Census gazetteer."""
    frame = county_centroids()
    frame["fips"] = frame["fips"].astype(str).str.zfill(5)
    return dict(zip(frame["fips"], frame["land_sqmi"], strict=True))


def validation_counties() -> list[County]:
    """Every county in either county-level validation sample, with its centroid.

    The state code comes from the samples rather than from the gazetteer,
    because the samples are what the fit joins against and a mismatch there
    would silently drop a blocked-CV fold.
    """
    base = Path(__file__).parent / "demo_outputs"
    wanted: set[str] = set()
    state_of: dict[str, str] = {}
    for name in SAMPLES:
        path = base / name
        if not path.exists():
            logger.warning("%s not present; skipping its counties", name)
            continue
        frame = pd.read_parquet(path, columns=["fips", "state"])
        fips = frame["fips"].astype(str).str.zfill(5)
        wanted |= set(fips)
        state_of |= dict(zip(fips, frame["state"], strict=True))
    if not wanted:
        return []
    centroids = county_centroids()
    centroids["fips"] = centroids["fips"].astype(str).str.zfill(5)
    chosen = centroids[centroids["fips"].isin(wanted)]
    return [
        County(
            row.fips, row["name"], state_of.get(row.fips, "??"),
            float(row.lat), float(row.lon),
        )
        for _, row in chosen.iterrows()
    ]


def main(argv: list[str] | None = None) -> int:
    """Measure terrain for every validation county and cache it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--footprint", default="micro", choices=["micro", "county"],
        help="'micro' is the 0.1 deg box the met is sampled on; 'county' is a "
             "box of the county's own area, which is the footprint the USDM "
             "and Storm-Events labels actually describe. Running both is what "
             "makes a null result interpretable - see county_terrain.county_box",
    )
    parser.add_argument("--surface-px", type=float, default=SURFACE_PX_M)
    parser.add_argument("--flow-px", type=float, default=FLOW_PX_M)
    parser.add_argument("--flow-pad-deg", type=float, default=FLOW_PAD_DEG)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # The per-tile chatter is one line per county otherwise.
    logging.getLogger("hazard_platform.sources.dem").setLevel(logging.WARNING)

    counties = validation_counties()
    if not counties:
        print("no validation samples on disk; run the validate_* scripts first")
        return 1
    boxes = None
    suffix = f"{args.surface_px:g}m"
    if args.footprint == "county":
        areas = county_areas()
        boxes = {
            c.fips: county_box(c.lat, c.lon, areas.get(c.fips, 0.0))
            for c in counties
        }
        suffix = f"county_{args.surface_px:g}m"
        sides = [(b[2] - b[0]) for b in boxes.values()]
        print(
            f"county footprints: {min(sides):.3f} to {max(sides):.3f} deg "
            f"(median {sorted(sides)[len(sides) // 2]:.3f})",
        )
    out = args.out or OUTPUT / f"county_terrain_{suffix}.parquet"
    print(f"{len(counties)} counties -> {out}")
    started = time.time()
    frame = load_or_build(
        out, counties,
        boxes=boxes,
        cache=SourceCache.from_env(),
        surface_px_m=args.surface_px,
        flow_px_m=args.flow_px,
        flow_pad_deg=args.flow_pad_deg,
    )
    if frame.empty:
        print("no terrain measured")
        return 1
    print(
        f"{len(frame)} counties, {frame.shape[1]} columns in "
        f"{time.time() - started:.0f}s",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
