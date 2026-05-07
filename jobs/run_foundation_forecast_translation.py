"""Run the Forecast Translation foundation engine (Phase B3).

Development/testing harness: builds a canonical grid from a domain config,
synthesizes a long-format ensemble forecast bundle (multiple members, mixed
horizons), runs :class:`ForecastFoundationPipeline`, and optionally writes
each foundation table as parquet.

Usage::

    python -m jobs.run_foundation_forecast_translation \
        --domain-config configs/domain/rhode_island.yaml \
        --issue-time 2026-04-25T00:00 \
        [--output-dir /tmp/foundation_forecast]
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
from hazard_platform.config.models import DomainConfig
from hazard_platform.foundation.forecast import (
    ForecastFoundationConfig,
    ForecastFoundationPipeline,
)
from hazard_platform.spatial.domain import build_domain_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_DEFAULT_HORIZONS_HOURS = (6, 24, 72, 168, 336, 720, 1500)
_DEFAULT_VARIABLES = ("temperature_mean_c", "precipitation_mm")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse forecast job command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument(
        "--issue-time",
        type=lambda s: datetime.datetime.fromisoformat(s),
        default=datetime.datetime(2026, 4, 25, 0, 0),
    )
    p.add_argument("--n-members", type=int, default=5)
    p.add_argument("--max-cells", type=int, default=None,
                   help="Cap cell count for development runs.")
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def _synthesize_forecast(
    grid: pd.DataFrame,
    domain: DomainConfig,
    issue_time: datetime.datetime,
    n_members: int,
) -> pd.DataFrame:
    """Synthesize a long-format ensemble forecast bundle for the grid."""
    seed = getattr(getattr(domain, "mock", None), "seed", 42)
    rng = np.random.default_rng(seed)
    issue_ts = pd.Timestamp(issue_time)
    n_cells = len(grid)
    n_h = len(_DEFAULT_HORIZONS_HOURS)
    n_var = len(_DEFAULT_VARIABLES)
    total = n_cells * n_members * n_h * n_var

    rows = total
    spatial_block = grid[
        [
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon",
        ]
    ].reset_index(drop=True)
    repeats_per_cell = n_members * n_h * n_var
    spatial = spatial_block.loc[spatial_block.index.repeat(repeats_per_cell)].reset_index(drop=True)

    members = np.tile(np.repeat(np.arange(n_members), n_h * n_var), n_cells)
    horizons = np.tile(np.repeat(_DEFAULT_HORIZONS_HOURS, n_var), n_cells * n_members)
    variables = np.tile(np.array(_DEFAULT_VARIABLES), n_cells * n_members * n_h)
    values = rng.standard_normal(rows) * 2.0 + 12.0
    valid_times = pd.to_datetime([issue_ts + pd.Timedelta(hours=int(h)) for h in horizons])

    return spatial.assign(
        forecast_issue_time=issue_ts,
        forecast_valid_time=valid_times,
        forecast_horizon_hours=horizons.astype(np.float64),
        ensemble_member=members.astype(np.int64),
        variable=variables,
        value=values,
        ensemble_system="gefs",
        quality_flag="ok",
        qc_group="forcing",
    )


def main(argv: list[str] | None = None) -> int:
    """Build grid, synthesize forecast bundle, run pipeline, write outputs."""
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    grid = build_domain_grid(domain)
    if args.max_cells is not None:
        grid = grid.iloc[: args.max_cells].reset_index(drop=True)
    logger.info("Built grid with %d cells", len(grid))

    fc = _synthesize_forecast(grid, domain, args.issue_time, args.n_members)
    logger.info(
        "Synthesized forecast bundle: %d rows (%d cells x %d members x %d horizons x %d vars)",
        len(fc), len(grid), args.n_members,
        len(_DEFAULT_HORIZONS_HOURS), len(_DEFAULT_VARIABLES),
    )

    pipeline = ForecastFoundationPipeline(ForecastFoundationConfig())
    outputs = pipeline.run(fc, source_forcing="mock_ensemble")

    logger.info("Produced %d foundation forecast tables", len(outputs))
    for name, df in outputs.items():
        logger.info("  foundation.%s: %d rows", name, len(df))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            if df.empty:
                continue
            out_path = args.output_dir / f"{name}.parquet"
            df.to_parquet(out_path, index=False)
            logger.info("Wrote %s", out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
