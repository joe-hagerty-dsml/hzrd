"""Run the Soil Physical State foundation engine (Phase B8).

Development harness: build a canonical RI grid, synthesize a daily
forcing frame (soil statics + saturation + soil temperature + gw_proxy
+ ponding), run :class:`SoilStateFoundationPipeline`, and optionally
write each output table as parquet.

Usage::

    python -m jobs.run_foundation_soil_state \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2026-01-01 --end 2026-03-31 \
        [--output-dir /tmp/foundation_soil_state]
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
from hazard_platform.foundation.soil_state import (
    SoilStateFoundationConfig,
    SoilStateFoundationPipeline,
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
                   default=datetime.date(2026, 1, 1))
    p.add_argument("--end", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2026, 3, 31))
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
    drainage_pool = np.array(["well", "moderately_well", "poorly", "very_poorly"])
    cell_drainage = drainage_pool[np.arange(n_cells) % len(drainage_pool)]

    repeated["awc_mm"] = 200.0
    repeated["drainage_class"] = np.repeat(cell_drainage, n_days)
    repeated["permeability_mm_h"] = 5.0 + 5.0 * rng.random(n)
    repeated["restrictive_depth_cm"] = 60.0
    repeated["clay_fraction"] = 0.20
    repeated["silt_fraction"] = 0.40

    doy = repeated["date"].dt.dayofyear.to_numpy()
    seasonal_t = -8.0 + 16.0 * np.sin(2 * np.pi * (doy - 80) / 365)
    repeated["saturation"] = np.clip(0.45 + 0.2 * rng.standard_normal(n), 0.0, 1.0)
    repeated["soil_temp_c"] = seasonal_t + 0.5 * rng.standard_normal(n)
    repeated["gw_proxy"] = np.clip(0.5 + 0.1 * rng.standard_normal(n), 0.0, 1.0)
    repeated["ponding_mm"] = np.clip(rng.exponential(1.0, n), 0.0, None)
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

    pipeline = SoilStateFoundationPipeline(SoilStateFoundationConfig())
    outputs = pipeline.run(forcing, source_forcing="mock")

    logger.info("Produced %d soil-state tables", len(outputs))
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
