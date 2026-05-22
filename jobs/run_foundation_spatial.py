"""Run the Spatial Topology and Geometry framework (Phase 5a).

Development/testing harness: builds a canonical grid from a domain config,
optionally builds an H3 hex frame, optionally loads a polygon set (state,
county, watershed, service_territory, feeder) from a GeoJSON / GeoPackage
file, and runs :class:`SpatialFrameworkPipeline`.

Usage::

    python -m jobs.run_foundation_spatial \
        --domain-config configs/domain/rhode_island.yaml \
        [--build-hex] \
        [--polygon state:/path/states.gpkg:STATE_FIPS] \
        [--polygon county:/path/counties.geojson:GEOID] \
        [--feature coast:/path/coast.geojson] \
        [--output-dir /tmp/foundation_spatial]

Production deployment will replace the GeoJSON loaders with Spark reads
from the silver Unity Catalog tables.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

import pandas as pd

from hazard_platform.config.loader import load_domain_config
from hazard_platform.foundation.spatial import (
    SpatialFrameworkConfig,
    SpatialFrameworkPipeline,
)
from hazard_platform.spatial.domain import build_domain_grid, build_fine_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_polygon(spec: str) -> tuple[str, Path, str]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"--polygon expects kind:path:id_col; got {spec!r}"
        )
    kind, path, id_col = parts
    return kind, Path(path), id_col


def _parse_feature(spec: str) -> tuple[str, Path]:
    parts = spec.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--feature expects kind:path; got {spec!r}"
        )
    kind, path = parts
    return kind, Path(path)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument(
        "--snapshot-date",
        type=lambda s: datetime.date.fromisoformat(s),
        default=datetime.date.today(),
    )
    p.add_argument(
        "--build-hex",
        action="store_true",
        help="Build a fine-resolution H3 hex frame and emit hex tables.",
    )
    p.add_argument(
        "--polygon",
        action="append",
        type=_parse_polygon,
        default=[],
        help="Polygon set as kind:path:id_col, e.g. state:states.gpkg:STATE_FIPS",
    )
    p.add_argument(
        "--feature",
        action="append",
        type=_parse_feature,
        default=[],
        help="Feature geometry for distance-to as kind:path",
    )
    p.add_argument(
        "--k-hex",
        type=int,
        default=1,
        help="Ring radius for hex neighbor graph.",
    )
    p.add_argument(
        "--k-grid",
        type=int,
        default=1,
        help="Chebyshev radius for grid neighbor graph.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, write each foundation.spatial_* table as parquet.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)

    grid = build_domain_grid(domain)
    # The spatial framework expects integer (grid_row, grid_col) on the grid
    # frame — build_domain_grid currently emits a string grid_cell_id only,
    # so derive a 1-D ordering as a stand-in. Replace with the real gridMET
    # row/col when the silver-side grid lands.
    if "grid_row" not in grid.columns or "grid_col" not in grid.columns:
        grid = grid.copy()
        grid["grid_row"] = 0
        grid["grid_col"] = list(range(len(grid)))

    logger.info("Built grid with %d cells", len(grid))

    hex_df: pd.DataFrame | None = None
    if args.build_hex:
        hex_df = build_fine_grid(domain).rename(
            columns={"h3_index_res10": "h3_index_res9"}
        )
        # When the fine grid resolution differs, we still expose it through the
        # H3 cell id column the rest of the platform consumes.
        if "grid_cell_id" not in hex_df.columns:
            hex_df = hex_df.merge(
                grid[["h3_index_res9", "grid_cell_id"]],
                on="h3_index_res9",
                how="left",
            )
        logger.info("Built hex frame with %d cells", len(hex_df))

    polygon_inputs: dict[str, tuple] = {}
    if args.polygon:
        import geopandas as gpd

        for kind, path, id_col in args.polygon:
            gdf = gpd.read_file(path)
            polygon_inputs[kind] = (gdf, id_col)
            logger.info("Loaded %d %s polygons from %s", len(gdf), kind, path)

    feature_inputs: dict[str, object] = {}
    if args.feature:
        import geopandas as gpd

        for kind, path in args.feature:
            gdf = gpd.read_file(path)
            feature_inputs[kind] = gdf
            logger.info("Loaded %d %s features from %s", len(gdf), kind, path)

    pipeline = SpatialFrameworkPipeline(SpatialFrameworkConfig())
    outputs = pipeline.run(
        grid,
        hex_df=hex_df,
        polygon_inputs=polygon_inputs,
        feature_inputs=feature_inputs,
        snapshot_date=pd.Timestamp(args.snapshot_date),
        k_hex=args.k_hex,
        k_grid=args.k_grid,
    )

    logger.info("Produced %d foundation.spatial_* tables", len(outputs))
    for name, df in outputs.items():
        logger.info("  foundation.%s: %d rows, %d cols", name, len(df), len(df.columns))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            out_path = args.output_dir / f"{name}.parquet"
            df.to_parquet(out_path, index=False)
            logger.info("Wrote %s", out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
