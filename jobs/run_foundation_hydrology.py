"""Run the Hydrologic State foundation engine (Phase B7).

Development harness: build a canonical RI grid, synthesize a daily
forcing frame (precipitation, ET0, soil/topo statics), run
:class:`HydrologyFoundationPipeline`, and optionally write each output
table as parquet.

Usage::

    python -m jobs.run_foundation_hydrology \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2026-04-01 --end 2026-05-31 \
        [--output-dir /tmp/foundation_hydro]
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
from hazard_platform.foundation.hydrology import (
    HydrologyFoundationConfig,
    HydrologyFoundationPipeline,
)
from hazard_platform.spatial.domain import build_domain_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument("--start", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2026, 4, 1))
    p.add_argument("--end", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2026, 5, 31))
    p.add_argument("--max-cells", type=int, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def _synthesize_forcing(
    grid: pd.DataFrame, domain: DomainConfig,
    start: datetime.date, end: datetime.date,
) -> pd.DataFrame:
    seed = getattr(getattr(domain, "mock", None), "seed", 42)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_cells = len(grid)
    n_days = len(dates)

    spatial = grid[
        ["h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
         "centroid_lat", "centroid_lon"]
    ].reset_index(drop=True)
    repeated = spatial.loc[spatial.index.repeat(n_days)].reset_index(drop=True)
    repeated["date"] = np.tile(dates.to_numpy(), n_cells)

    n = len(repeated)
    repeated["precip_mm"] = np.clip(rng.exponential(2.0, n), 0.0, None)
    repeated["et0_mm_day"] = np.clip(3.0 + 0.8 * rng.standard_normal(n), 0.0, None)
    hsg_pool = np.array(["A", "B", "C", "D"])
    repeated["awc_mm"] = 200.0
    # One HSG per cell, repeated.
    cell_hsg = hsg_pool[np.arange(n_cells) % len(hsg_pool)]
    repeated["hsg"] = np.repeat(cell_hsg, n_days)
    repeated["slope_deg"] = 5.0
    repeated["twi"] = 8.0
    repeated["flow_accumulation"] = 5.0
    return repeated


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    grid = build_domain_grid(domain)
    if args.max_cells is not None:
        grid = grid.iloc[: args.max_cells].reset_index(drop=True)
    logger.info("Built grid with %d cells", len(grid))

    forcing = _synthesize_forcing(grid, domain, args.start, args.end)
    logger.info("Synthesized forcing: %d rows", len(forcing))

    pipeline = HydrologyFoundationPipeline(HydrologyFoundationConfig())
    outputs = pipeline.run(forcing, source_forcing="mock")

    logger.info("Produced %d hydrology tables", len(outputs))
    for name, df in outputs.items():
        logger.info("  foundation.%s: %d rows", name, len(df))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            if df.empty:
                continue
            df.to_parquet(args.output_dir / f"{name}.parquet", index=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
