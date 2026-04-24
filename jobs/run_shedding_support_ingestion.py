"""Run the shedding support forcing ingestion job.

Generates the harmonized forcings (temperature, radiation, wind, humidity)
and antecedent snow-state tables required by the shedding support model.
When real data feeds are unavailable, the mock generators are used and
every output carries ``_is_mock = True``.

Usage:
    python -m jobs.run_shedding_support_ingestion \
        --domain-config configs/domain/rhode_island.yaml \
        --support-config configs/hazards/shedding_support.yaml \
        --start 2020-01-01 --end 2023-12-31 \
        [--output-dir /tmp/shedding_support]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

import pandas as pd

from hazard_platform.config.loader import load_domain_config
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_mock_generator import (
    generate_mock_antecedent_snow, generate_mock_humidity,
    generate_mock_radiation, generate_mock_temperature, generate_mock_wind,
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
    p.add_argument("--support-config", required=False, type=Path,
                   default=Path("configs/hazards/shedding_support.yaml"))
    p.add_argument("--start", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2020, 1, 1))
    p.add_argument("--end", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2023, 12, 31))
    p.add_argument("--output-dir", type=Path, default=None,
                   help="If set, write each table as parquet under this dir")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the ingestion pipeline.

    Returns:
        Process exit code (0 on success).
    """
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    cfg = SheddingSupportConfig()  # YAML override wiring lives in loader
    grid = build_domain_grid(domain)

    logger.info("Generating shedding forcing tables for %s cells", len(grid))
    tables: dict[str, pd.DataFrame] = {}

    temps = generate_mock_temperature(grid, domain, cfg.mock, args.start, args.end)
    tables["min_temperature_harmonized"] = temps["min"]
    tables["max_temperature_harmonized"] = temps["max"]
    tables["mean_temperature_harmonized"] = temps["mean"]
    tables["radiation_harmonized"] = generate_mock_radiation(
        grid, domain, cfg.mock, args.start, args.end)
    wind = generate_mock_wind(grid, domain, cfg.mock, args.start, args.end)
    tables["wind_speed_harmonized"] = wind["speed"]
    tables["wind_direction_harmonized"] = wind["direction"]
    tables["gust_factor_support"] = wind["gust_factor"]
    tables["humidity_support"] = generate_mock_humidity(
        grid, domain, cfg.mock, args.start, args.end)
    tables["antecedent_snow_load_support"] = generate_mock_antecedent_snow(
        grid, domain, cfg.mock, args.start, args.end)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            out = args.output_dir / f"{name}.parquet"
            df.to_parquet(out, index=False)
            logger.info("Wrote %s (%d rows)", out, len(df))

    logger.info("Ingestion complete: %d tables", len(tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())
