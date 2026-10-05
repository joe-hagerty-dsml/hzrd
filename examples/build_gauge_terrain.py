"""Cell-scale terrain for every USGS gauge in the streamflow validation.

Why this exists, and why it is not the county build
---------------------------------------------------

The county-level fits aggregate terrain over a 50 km footprint because that is
what the USDM and Storm-Events labels describe. That aggregation destroys the
thing the high-fidelity DEM was built for. Measured per H3 res-9 cell on Rhode
Island, hillslope position, direction, routed flow and total curvature each
carry over 99 % of their variance independently of elevation and slope - and
measured per **county**, ``heat_load_index`` turns out to be 97.9 % latitude,
because averaging McCune & Keon's index over thousands of cells averages the
slope and aspect out of it and leaves the latitude term.

So a county-scale null result says little about terrain and a lot about label
resolution. The stream gauges are the one observed outcome in this platform
defined at **cell** scale: 333 H3 res-9 cells, one per gauge, each with its own
daily high-flow label. This script measures the terrain of those cells.

Each gauge gets its own small request rather than a state-wide raster, which is
what makes it affordable: a 0.02 degree box at 10 m is 220 px a side, and the
padded hydrology raster at 60 m is 0.3 Mpx. 333 gauges take roughly half an
hour against several hours for 118 county footprints.

What the hydrology pad buys, and what it does not
-------------------------------------------------

``FLOW_PAD_DEG`` of 0.15 (about 17 km) captures the drainage that sets TWI and
HAND for a small basin, which is what the validation selects for - the gauges
span 8 to 53 square miles of drainage area. It does NOT capture the full
catchment of a large river, so ``flow_accumulation`` remains a floor rather
than a measurement. Prefer TWI and HAND, which are defined relative to the
nearest channel.

Usage::

    python examples/build_gauge_terrain.py
    python examples/build_gauge_terrain.py --surface-px 3 --box-deg 0.03
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from county_terrain import PARAMETERS, SPREAD_PARAMETERS, _aggregate

from hazard_platform.sources import dem
from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).parent / "demo_outputs" / "terrain_v2"
GAUGE_SAMPLE = (
    Path(__file__).parent / "demo_outputs" / "flood_streamflow_validation"
    / "gauge_days.parquet"
)

#: Box side around the gauge cell's centroid, in degrees. 0.02 is ~2.2 km,
#: which comfortably contains an H3 res-9 cell (~174 m across) plus the
#: neighbourhood the local kernels read.
BOX_DEG = 0.02

#: Surface resolution. The point of the gauge-scale test is that cell-scale
#: terrain survives here, so this stays fine.
SURFACE_PX_M = 10.0

#: Hydrology resolution and pad. See the module docstring on what the pad
#: does and does not capture.
FLOW_PX_M = 60.0
FLOW_PAD_DEG = 0.15


def gauge_cells() -> pd.DataFrame:
    """One row per gauge cell: ``h3_index_res9``, ``state`` and its centroid."""
    import h3

    if not GAUGE_SAMPLE.exists():
        raise FileNotFoundError(
            f"{GAUGE_SAMPLE} missing; run validate_flood_streamflow.py first",
        )
    frame = pd.read_parquet(GAUGE_SAMPLE, columns=["h3_index_res9", "state"])
    cells = frame.drop_duplicates("h3_index_res9").reset_index(drop=True)
    centres = [h3.cell_to_latlng(c) for c in cells["h3_index_res9"]]
    cells["centroid_lat"] = [p[0] for p in centres]
    cells["centroid_lon"] = [p[1] for p in centres]
    return cells


def gauge_terrain(
    cells: pd.DataFrame,
    *,
    cache: SourceCache | None = None,
    box_deg: float = BOX_DEG,
    surface_px_m: float = SURFACE_PX_M,
    flow_px_m: float = FLOW_PX_M,
    flow_pad_deg: float = FLOW_PAD_DEG,
) -> pd.DataFrame:
    """Terrain for each gauge's own H3 cell, at cell scale.

    Unlike the county build this keeps the **cell** row rather than averaging
    over a footprint: the gauge label is a property of that cell's basin, so
    the predictor should be too. A box that resolves no land - a gauge on a
    tidal reach, say - is skipped with a warning.
    """
    cache = cache or SourceCache.from_env()
    rows: list[dict[str, object]] = []
    total = len(cells)
    for n, row in enumerate(cells.itertuples(index=False), start=1):
        half = box_deg / 2.0
        try:
            frame = dem.cell_terrain(
                row.centroid_lon - half, row.centroid_lat - half,
                row.centroid_lon + half, row.centroid_lat + half,
                resolution=9,
                target_px_m=surface_px_m,
                flow_scales=dem.FlowScales(
                    pixel_size_m=flow_px_m, edge_pad_deg=flow_pad_deg,
                ),
                cache=cache,
            )
        except Exception as exc:
            logger.warning(
                "%s %s: terrain unavailable (%s: %s)",
                row.state, row.h3_index_res9, type(exc).__name__, exc,
            )
            continue
        if frame.empty:
            logger.warning("%s %s: no land in the box", row.state, row.h3_index_res9)
            continue
        # Prefer the gauge's OWN cell; fall back to the box mean only if the
        # requested cell did not resolve, and record which happened.
        exact = frame[frame["h3_index"] == row.h3_index_res9]
        record: dict[str, object] = {
            "h3_index_res9": row.h3_index_res9,
            "state": row.state,
            "centroid_lat": row.centroid_lat,
            "centroid_lon": row.centroid_lon,
            "terrain_is_exact_cell": bool(len(exact)),
        }
        source = exact if len(exact) else frame
        record |= _aggregate(source)
        for column in (*PARAMETERS, *(f"{p}_across_cells_std" for p in SPREAD_PARAMETERS)):
            record.setdefault(column, float("nan"))
        rows.append(record)
        if n % 25 == 0 or n == total:
            logger.info("gauge terrain: %d/%d", n, total)
    return (
        pd.DataFrame(rows).sort_values("h3_index_res9").reset_index(drop=True)
        if rows else pd.DataFrame()
    )


def main(argv: list[str] | None = None) -> int:
    """Measure cell-scale terrain for every gauge cell and cache it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box-deg", type=float, default=BOX_DEG)
    parser.add_argument("--surface-px", type=float, default=SURFACE_PX_M)
    parser.add_argument("--flow-px", type=float, default=FLOW_PX_M)
    parser.add_argument("--flow-pad-deg", type=float, default=FLOW_PAD_DEG)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("hazard_platform.sources.dem").setLevel(logging.WARNING)

    cells = gauge_cells()
    out = args.out or OUTPUT / f"gauge_terrain_{args.surface_px:g}m.parquet"
    if out.exists():
        print(f"already built: {out}")
        return 0
    print(f"{len(cells)} gauge cells -> {out}")
    started = time.time()
    frame = gauge_terrain(
        cells,
        cache=SourceCache.from_env(),
        box_deg=args.box_deg,
        surface_px_m=args.surface_px,
        flow_px_m=args.flow_px,
        flow_pad_deg=args.flow_pad_deg,
    )
    if frame.empty:
        print("no gauge terrain measured")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    exact = int(frame["terrain_is_exact_cell"].sum())
    print(
        f"{len(frame)} gauge cells ({exact} resolved their exact H3 cell) in "
        f"{time.time() - started:.0f}s -> {out}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
