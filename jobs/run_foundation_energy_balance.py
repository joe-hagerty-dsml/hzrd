"""Run the Land-Surface Energy Balance foundation engine (Phase B4).

Development harness: build a canonical RI grid from a domain config,
synthesize a daily mock met-forcing frame, run
:class:`EnergyBalanceFoundationPipeline`, and optionally write each
output table as parquet.

Usage::

    python -m jobs.run_foundation_energy_balance \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2026-01-01 --end 2026-01-31 \
        [--output-dir /tmp/foundation_energy]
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
from hazard_platform.foundation.energy_balance import (
    EnergyBalanceFoundationConfig,
    EnergyBalanceFoundationPipeline,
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
                   default=datetime.date(2026, 1, 31))
    p.add_argument("--max-cells", type=int, default=None,
                   help="Cap cell count for development runs.")
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def _synthesize_forcing(
    grid: pd.DataFrame, domain: DomainConfig,
    start: datetime.date, end: datetime.date,
) -> pd.DataFrame:
    """Synthesize a mock met-forcing frame: cells x daily timesteps."""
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
    doy = repeated["date"].dt.dayofyear.to_numpy()
    seasonal = -8.0 + 18.0 * np.sin(2 * np.pi * (doy - 80) / 365)  # cool winter, warm summer
    repeated["t_min_c"] = seasonal - 4.0 + rng.standard_normal(n)
    repeated["t_max_c"] = seasonal + 6.0 + rng.standard_normal(n)
    repeated["sw_in_w_m2"] = np.clip(
        450.0 + 250.0 * np.sin(2 * np.pi * (doy - 80) / 365)
        + 60.0 * rng.standard_normal(n),
        0.0, None,
    )
    repeated["vpd_kpa"] = np.clip(
        0.6 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365)
        + 0.2 * rng.standard_normal(n),
        0.0, None,
    )
    repeated["wind_mps"] = np.clip(4.0 + 1.5 * rng.standard_normal(n), 0.0, None)
    repeated["humidity_proxy"] = np.clip(0.6 + 0.15 * rng.standard_normal(n), 0.0, 1.0)
    repeated["albedo"] = 0.23
    repeated["saturation"] = np.clip(0.4 + 0.2 * rng.standard_normal(n), 0.0, 1.0)
    repeated["time_of_wetness"] = np.clip(0.5 + 0.2 * rng.standard_normal(n), 0.0, 1.0)
    repeated["solar_exposure"] = np.clip(0.6 + 0.1 * rng.standard_normal(n), 0.0, 1.0)
    repeated["z0_m"] = 0.05
    repeated["land_cover_modifier"] = 0.0
    return repeated


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    grid = build_domain_grid(domain)
    if args.max_cells is not None:
        grid = grid.iloc[: args.max_cells].reset_index(drop=True)
    logger.info("Built grid with %d cells", len(grid))

    forcing = _synthesize_forcing(grid, domain, args.start, args.end)
    logger.info("Synthesized forcing: %d rows (%d cells x %d days)",
                len(forcing), len(grid), (args.end - args.start).days + 1)

    pipeline = EnergyBalanceFoundationPipeline(EnergyBalanceFoundationConfig())
    outputs = pipeline.run(forcing, source_forcing="mock")

    logger.info("Produced %d energy balance tables", len(outputs))
    for name, df in outputs.items():
        logger.info("  foundation.%s: %d rows", name, len(df))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            if df.empty:
                continue
            df.to_parquet(args.output_dir / f"{name}.parquet", index=False)
            logger.info("Wrote %s", args.output_dir / f"{name}.parquet")

    return 0


if __name__ == "__main__":
    sys.exit(main())
