"""Run the Climatology / Anomaly / Event foundation engine (Phase B2).

Development/testing harness: builds a canonical grid from a domain config,
synthesizes long-format observations for a couple of variables, runs
:class:`ClimatologyFoundationPipeline`, and optionally writes each of the 8
``foundation.climatology_*`` / related outputs as parquet.

Usage::

    python -m jobs.run_foundation_climatology \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2020-01-01 --end 2024-12-31 \
        [--output-dir /tmp/foundation_climatology]

Production deployment will replace the synthetic time series with a Spark
read from harmonized silver forcing tables (``silver.obs_temperature``,
``silver.obs_precipitation``, etc.) and a Delta write via
``hazard_platform.catalog.publisher``.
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
from hazard_platform.foundation.climatology import (
    ClimatologyFoundationConfig,
    ClimatologyFoundationPipeline,
)
from hazard_platform.spatial.domain import build_domain_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Default thresholds (Celsius for temperature, mm/day for precipitation).
_DEFAULT_THRESHOLDS = {"temperature_mean_c": 25.0, "precipitation_mm": 25.0}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse climatology job command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument(
        "--start",
        type=lambda s: datetime.date.fromisoformat(s),
        default=datetime.date(2020, 1, 1),
    )
    p.add_argument(
        "--end",
        type=lambda s: datetime.date.fromisoformat(s),
        default=datetime.date(2024, 12, 31),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, write each foundation table as parquet.",
    )
    return p.parse_args(argv)


def _synthesize_observations(
    grid: pd.DataFrame,
    domain: DomainConfig,
    start: datetime.date,
    end: datetime.date,
) -> pd.DataFrame:
    """Synthesize long-format temperature + precipitation observations.

    Each cell gets a year-cycle plus a random-walk-like noise term seeded
    from ``domain.mock.seed``. Real production runs would consume harmonized
    silver forcing tables here.
    """
    seed = getattr(getattr(domain, "mock", None), "seed", 42)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    n_cells = len(grid)

    # Vectorized synthesis: shape (n_cells, n_days)
    doy = dates.dayofyear.to_numpy()
    seasonal_temp = 12.0 + 12.0 * np.sin(2 * np.pi * (doy - 80) / 365)
    seasonal_precip = 3.0 + 1.5 * np.sin(2 * np.pi * (doy - 200) / 365)
    temp_grid = seasonal_temp[None, :] + rng.standard_normal((n_cells, n_days)) * 2.0
    precip_grid = np.clip(
        seasonal_precip[None, :] + rng.standard_normal((n_cells, n_days)) * 5.0, 0.0, None,
    )

    spatial = grid[
        [
            "h3_index_res9", "grid_cell_id", "h3_res7", "h3_res8",
            "centroid_lat", "centroid_lon",
        ]
    ].reset_index(drop=True)
    pieces: list[pd.DataFrame] = []
    for var, grid_vals in (("temperature_mean_c", temp_grid),
                           ("precipitation_mm", precip_grid)):
        piece = (
            spatial.loc[spatial.index.repeat(n_days)]
            .reset_index(drop=True)
            .assign(
                date=np.tile(dates, n_cells),
                variable=var,
                value=grid_vals.reshape(-1),
            )
        )
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint: build grid, synthesize obs, run pipeline, write outputs."""
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    grid = build_domain_grid(domain)
    logger.info("Built grid with %d cells", len(grid))

    obs = _synthesize_observations(grid, domain, args.start, args.end)
    logger.info(
        "Synthesized observations: %d rows (%d cells x %d days x %d variables)",
        len(obs),
        len(grid),
        (args.end - args.start).days + 1,
        obs["variable"].nunique(),
    )

    pipeline = ClimatologyFoundationPipeline(ClimatologyFoundationConfig())
    outputs = pipeline.run(obs, thresholds=_DEFAULT_THRESHOLDS, source_forcing="mock_silver")

    logger.info("Produced %d foundation climatology tables", len(outputs))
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
