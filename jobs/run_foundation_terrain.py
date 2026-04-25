"""Run the Terrain Exposure and Shelter foundation engine (Phase B1).

Development/testing harness: builds a canonical grid from a domain config,
synthesizes silver-shaped terrain / landcover / coast inputs via the mock
generators, runs :class:`TerrainFoundationPipeline`, and optionally writes
each of the 13 ``foundation.terrain_*`` outputs as parquet.

Usage::

    python -m jobs.run_foundation_terrain \
        --domain-config configs/domain/rhode_island.yaml \
        [--output-dir /tmp/foundation_terrain]

Production deployment will replace the mock-based input assembly with a
Spark read from the silver Unity Catalog tables and a Delta write via
``hazard_platform.catalog.publisher``.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

import pandas as pd

from hazard_platform.config.loader import load_domain_config
from hazard_platform.config.models import DomainConfig
from hazard_platform.foundation.terrain import (
    TerrainFoundationConfig,
    TerrainFoundationPipeline,
)
from hazard_platform.mock.coast import generate_mock_coast
from hazard_platform.mock.landcover import generate_mock_landcover
from hazard_platform.mock.terrain import generate_mock_terrain
from hazard_platform.spatial.domain import build_domain_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse terrain job command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument(
        "--snapshot-date",
        type=lambda s: datetime.date.fromisoformat(s),
        default=datetime.date.today(),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, write each foundation.terrain_* table as parquet.",
    )
    return p.parse_args(argv)


def _assemble_silver_inputs(
    grid: pd.DataFrame,
    domain: DomainConfig,
    snapshot_date: datetime.date,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Materialize silver-shaped terrain/landcover/coast frames from mocks.

    The mock generators preserve row order of ``grid`` but do not carry the
    H3 spatial keys; we attach them by index alignment here so the resulting
    frames match the ``silver.terrain`` / ``silver.landcover`` / ``silver.coast``
    contracts expected by :class:`TerrainFoundationPipeline`.
    """
    grid = grid.reset_index(drop=True)
    hex_ids = grid["h3_index_res9"].to_numpy()

    mock_terrain = generate_mock_terrain(grid, domain).reset_index(drop=True)
    terrain = mock_terrain.assign(
        h3_index_res9=hex_ids,
        grid_cell_id=grid["grid_cell_id"].to_numpy(),
        h3_res7=grid["h3_res7"].to_numpy(),
        h3_res8=grid["h3_res8"].to_numpy(),
        centroid_lat=grid["centroid_lat"].to_numpy(),
        centroid_lon=grid["centroid_lon"].to_numpy(),
        valid_from=snapshot_date,
    )

    landcover = (
        generate_mock_landcover(grid, domain)
        .reset_index(drop=True)
        .assign(h3_index_res9=hex_ids)
    )
    coast = (
        generate_mock_coast(grid, domain)
        .reset_index(drop=True)
        .assign(h3_index_res9=hex_ids)
    )
    return terrain, landcover, coast


def main(argv: list[str] | None = None) -> int:
    """Entrypoint: build grid, assemble silver mocks, run pipeline, write outputs."""
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    grid = build_domain_grid(domain)
    logger.info("Built grid with %d cells", len(grid))

    terrain_df, landcover_df, coast_df = _assemble_silver_inputs(
        grid, domain, args.snapshot_date,
    )
    logger.info(
        "Silver inputs: terrain=%d landcover=%d coast=%d",
        len(terrain_df), len(landcover_df), len(coast_df),
    )

    pipeline = TerrainFoundationPipeline(TerrainFoundationConfig())
    outputs = pipeline.run(terrain_df, landcover_df, coast_df, source_forcing="mock_silver")

    logger.info("Produced %d foundation.terrain_* tables", len(outputs))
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
