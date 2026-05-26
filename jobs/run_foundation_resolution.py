"""Run the Multi-Scale Resolution framework (Phase 5c).

Development/testing harness: builds a canonical coarse grid + a fine H3 hex
frame from a domain config, then runs :class:`ResolutionFrameworkPipeline` to
emit the 4 ``foundation.resolution_*`` tables. With ``--demo-downscale`` it
also synthesizes a coarse met field on the grid and a polygon grouping on the
hexes so the downscaling / aggregation quality-summary tables are populated.

Usage::

    python -m jobs.run_foundation_resolution \
        --domain-config configs/domain/rhode_island.yaml \
        [--demo-downscale] \
        [--output-dir /tmp/foundation_resolution]

Production deployment replaces the synthetic met / polygon inputs with Spark
reads from the silver Unity Catalog tables.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hazard_platform.config.loader import load_domain_config
from hazard_platform.foundation.resolution import (
    ResolutionFrameworkConfig,
    ResolutionFrameworkPipeline,
)
from hazard_platform.spatial.domain import build_domain_grid, build_fine_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument(
        "--snapshot-date",
        type=lambda s: datetime.date.fromisoformat(s),
        default=datetime.date.today(),
    )
    p.add_argument(
        "--demo-downscale",
        action="store_true",
        help="Synthesize coarse met + polygon grouping to populate the quality tables.",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the domain grid/hex frames and run the resolution pipeline."""
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)

    grid = build_domain_grid(domain)
    logger.info("Built coarse grid with %d cells", len(grid))

    # build_fine_grid returns both the fine (res-10) id and its coarse parent
    # res-9 id. Use the fine id as the target hex id, dropping the parent first
    # to avoid a duplicate column name after the rename. Source assignment then
    # falls back to nearest-centroid inside the crosswalk builder.
    hex_df = build_fine_grid(domain)
    hex_df = hex_df.drop(columns=[c for c in ("h3_index_res9",) if c in hex_df.columns])
    hex_df = hex_df.rename(columns={"h3_index_res10": "h3_index_res9"})
    logger.info("Built fine hex frame with %d cells", len(hex_df))

    source_met_df = None
    downscale_vars = None
    aggregation_inputs = None
    aggregate_vars = None
    if args.demo_downscale:
        rng = np.random.default_rng(7)
        source_met_df = grid.copy()
        # A smooth coarse temperature field varying with latitude.
        source_met_df["temperature_c"] = (
            10.0 + (grid["centroid_lat"] - grid["centroid_lat"].mean()) * 50.0
        )
        source_met_df["elevation_m"] = np.linspace(10.0, 120.0, len(grid))
        downscale_vars = [("temperature_c", "nearest"), ("temperature_c", "bilinear")]

        aggregation_inputs = hex_df.copy()
        aggregation_inputs["polygon_id"] = rng.integers(0, 3, size=len(hex_df))
        aggregation_inputs["temperature_c"] = 10.0 + rng.normal(0, 2, size=len(hex_df))
        aggregate_vars = [("temperature_c", "mean")]

    pipeline = ResolutionFrameworkPipeline(ResolutionFrameworkConfig())
    outputs = pipeline.run(
        grid,
        hex_df=hex_df,
        source_met_df=source_met_df,
        downscale_vars=downscale_vars,
        aggregation_inputs=aggregation_inputs,
        aggregate_vars=aggregate_vars,
        snapshot_date=pd.Timestamp(args.snapshot_date),
    )

    logger.info("Produced %d foundation.resolution_* tables", len(outputs))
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
