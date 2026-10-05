"""Measure how much terrain variance the platform was NOT already carrying.

The hazard pipelines read two terrain columns, ``elevation_m`` and
``slope_deg``. This script reads the full DEM derivative suite from
:mod:`hazard_platform.sources.dem` for a state, then asks of every new
parameter: *how much of your variance is already in those two columns?*

Anything whose variance is almost entirely explained by elevation and slope is
a restatement and should not be added - it buys collinearity, not skill. What
is left is the terrain information the models structurally could not see at any
resolution, because it was never in those two numbers.

It also measures the two columns that were not refined but **replaced**: aspect
was a correlated random field scaled to 0-360 degrees, and flow accumulation
was a monotone function of elevation and slope.

Usage
-----

    python examples/measure_terrain_variance.py --state RI --px 10
    python examples/measure_terrain_variance.py --state RI --px 3 --max-download-mb 4000

Resolution is the main cost knob. Over Rhode Island: 10 m is 25 tiles and
~340 MB, 3 m is 187 tiles and 2.9 GB, 1 m is 1617 tiles and 26 GB. The
download is cached, so a second run at the same resolution is free.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.sources import dem
from hazard_platform.sources.cache import SourceCache

logger = logging.getLogger(__name__)

#: Columns that describe the measurement rather than the terrain.
_METADATA = frozenset({
    "h3_index", "land_pixels", "water_pixels", "flow_pixels",
    "pixel_size_m", "pixel_size_east_m", "pixel_size_north_m",
    "flow_pixel_size_m", "tpi_radius_m", "roughness_radius_m",
    "elevation_min_m", "elevation_max_m",
})

#: The two columns the hazard pipelines already have.
_BASELINE = ("elevation_m", "slope_deg")


def variance_not_in_baseline(frame: pd.DataFrame) -> pd.DataFrame:
    """For each parameter, the share of its variance not in elevation + slope.

    Computed as ``1 - R^2`` of an ordinary least-squares fit on the two
    baseline columns plus an intercept. A high share means the parameter
    carries information the existing terrain terms cannot reach; a low share
    means it is a restatement of them.

    This is a statement about *independence*, not about predictive value. A
    parameter can be 99 % independent of slope and still have nothing to do
    with any hazard. It bounds what is possible, which is the question worth
    answering before any fitting.
    """
    usable = frame[frame["land_pixels"].fillna(0) > 50]
    base = usable[list(_BASELINE)]
    rows = []
    for column in usable.columns:
        if column in _METADATA or column in _BASELINE or column == "aspect_deg":
            continue
        series = usable[column]
        if not np.issubdtype(series.dtype, np.number):
            continue
        keep = series.notna() & base.notna().all(axis=1)
        if int(keep.sum()) < 100 or float(series[keep].std()) == 0.0:
            continue
        design = np.column_stack([
            np.ones(int(keep.sum())),
            base["elevation_m"][keep].to_numpy(),
            base["slope_deg"][keep].to_numpy(),
        ])
        target = series[keep].to_numpy()
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        explained = 1.0 - (target - design @ beta).var() / target.var()
        rows.append({
            "parameter": column,
            "n": int(keep.sum()),
            "r_elevation": float(np.corrcoef(target, design[:, 1])[0, 1]),
            "r_slope": float(np.corrcoef(target, design[:, 2])[0, 1]),
            "explained_by_baseline": float(explained),
            "pct_variance_new": float(100.0 * (1.0 - explained)),
        })
    out = pd.DataFrame(rows)
    # aspect_deg is excluded above and that is deliberate: it is circular, so
    # a linear R^2 against it is meaningless. northness, eastness and
    # aspect_consistency carry the same information in a form that can be
    # regressed, which is exactly why they exist.
    return out.sort_values("pct_variance_new", ascending=False).reset_index(drop=True)


def compare_against_the_mock(
    frame: pd.DataFrame, domain_config: Path,
) -> dict[str, float]:
    """Measure the mock terrain this replaces, on the same cells.

    Aspect is compared circularly: the arithmetic difference of two azimuths is
    not an error (350 and 10 degrees are 20 apart, not 340), so the comparison
    folds to the shorter arc. Pure chance on that metric is a mean absolute
    error of 90 degrees and a 25 % chance of landing within 45.
    """
    import h3

    from hazard_platform.config.loader import load_domain_config
    from hazard_platform.mock.terrain import generate_mock_terrain

    config = load_domain_config(domain_config)
    measured = frame[frame["land_pixels"].fillna(0) > 50].reset_index(drop=True)
    centres = [h3.cell_to_latlng(c) for c in measured["h3_index"]]
    grid = pd.DataFrame({
        "h3_index_res9": measured["h3_index"],
        "centroid_lat": [p[0] for p in centres],
        "centroid_lon": [p[1] for p in centres],
    })
    mock = generate_mock_terrain(grid, config).reset_index(drop=True)

    has_aspect = measured["aspect_deg"].notna().to_numpy()
    mock_az = mock["aspect_deg"].to_numpy()[has_aspect]
    real_az = measured["aspect_deg"].to_numpy()[has_aspect]
    arc = np.abs((mock_az - real_az + 180.0) % 360.0 - 180.0)

    out = {
        "aspect_cells": float(has_aspect.sum()),
        "aspect_mean_abs_arc_deg": float(arc.mean()),
        "aspect_within_45_deg_pct": float(100.0 * (arc < 45.0).mean()),
        "aspect_r_northness": float(np.corrcoef(
            np.cos(np.radians(mock_az)), np.cos(np.radians(real_az)),
        )[0, 1]),
        "aspect_r_eastness": float(np.corrcoef(
            np.sin(np.radians(mock_az)), np.sin(np.radians(real_az)),
        )[0, 1]),
        "slope_mock_mean_deg": float(mock["slope_deg"].mean()),
        "slope_measured_mean_deg": float(measured["slope_deg"].mean()),
        "slope_r": float(np.corrcoef(mock["slope_deg"], measured["slope_deg"])[0, 1]),
        "elevation_mock_mean_m": float(mock["elevation_m"].mean()),
        "elevation_measured_mean_m": float(measured["elevation_m"].mean()),
        "elevation_r": float(np.corrcoef(
            mock["elevation_m"], measured["elevation_m"],
        )[0, 1]),
    }

    routed = measured[measured["flow_accumulation"].notna()]
    if not routed.empty:
        from scipy.stats import spearmanr

        # The proxy state_runner builds, reproduced here so the comparison is
        # against the expression actually in use rather than a paraphrase.
        elevation = routed["elevation_m"]
        reference = float(elevation.mean())
        relief = (reference - elevation).clip(lower=0.0) / max(
            float(elevation.std() or 1.0), 1.0,
        )
        proxy = (
            10.0 + 40.0 * relief / (1.0 + routed["slope_deg"].clip(lower=0.0))
        ).clip(1.0, 500.0)
        out |= {
            "flow_cells": float(len(routed)),
            "flow_proxy_median": float(proxy.median()),
            "flow_routed_median": float(routed["flow_accumulation"].median()),
            "flow_routed_max": float(routed["flow_accumulation"].max()),
            "flow_spearman": float(spearmanr(proxy, routed["flow_accumulation"]).statistic),
            "flow_shared_log_variance_pct": float(100.0 * np.corrcoef(
                np.log(proxy), np.log(routed["flow_accumulation"]),
            )[0, 1] ** 2),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    """Read a state's terrain, then report what it adds over elevation and slope."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="RI")
    parser.add_argument("--px", type=float, default=10.0, help="target DEM pixel size, m")
    parser.add_argument("--resolution", type=int, default=9, help="H3 resolution")
    parser.add_argument("--flow-px", type=float, default=30.0, help="hydrology pixel size, m")
    parser.add_argument("--max-download-mb", type=float, default=4096.0)
    parser.add_argument(
        "--domain-config", type=Path, default=Path("configs/domain/rhode_island.yaml"),
    )
    parser.add_argument("--out", type=Path, default=None, help="write the frame as parquet")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    )
    from hazard_platform.orchestration.state_bbox import bbox_for_state

    state = bbox_for_state(args.state)
    plan = dem.tile_plan(
        state.min_lon, state.min_lat, state.max_lon, state.max_lat, target_px_m=args.px,
    )
    logger.info("plan: %s", plan.describe())

    frame = dem.cell_terrain(
        state.min_lon, state.min_lat, state.max_lon, state.max_lat,
        resolution=args.resolution,
        target_px_m=args.px,
        flow_scales=dem.FlowScales(pixel_size_m=args.flow_px),
        cache=SourceCache.from_env(),
        max_download_mb=args.max_download_mb,
    )
    if frame.empty:
        logger.error("no terrain measured for %s", args.state)
        return 1
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(args.out)
        logger.info("wrote %s", args.out)

    land = frame[frame["land_pixels"].fillna(0) > 50]
    print(
        f"\n{args.state.upper()}: {len(land)} land cells at H3 res {args.resolution}, "
        f"{frame['pixel_size_m'].dropna().iloc[0]:.1f} m surface DEM, "
        f"{frame['flow_pixel_size_m'].dropna().iloc[0]:.1f} m hydrology\n",
    )

    print("Variance NOT already in elevation + slope")
    print("-" * 78)
    print(variance_not_in_baseline(frame).round(3).to_string(index=False))

    try:
        mock = compare_against_the_mock(frame, args.domain_config)
    except Exception as exc:  # the mock comparison is a bonus, not the point
        logger.warning("mock comparison unavailable (%s: %s)", type(exc).__name__, exc)
        return 0
    print("\nAgainst the mock values these replace")
    print("-" * 78)
    for key, value in mock.items():
        print(f"  {key:34s} {value:12.4f}")
    print(
        "\n  (Chance on the aspect arc metric is a 90.0 deg mean absolute error "
        "and 25 % within 45 deg.)",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
