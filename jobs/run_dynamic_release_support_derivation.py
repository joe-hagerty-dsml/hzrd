"""Run the full dynamic-release / line-slap precursor derivation pipeline.

Usage:
    python -m jobs.run_dynamic_release_support_derivation \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2020-01-01 --end 2023-12-31 \
        [--output-dir /tmp/dynamic_release]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

from hazard_platform.config.loader import load_domain_config
from hazard_platform.features.dynamic_release_support.config import (
    DynamicReleaseSupportConfig,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_support_builder import (  # noqa: E501
    DynamicReleaseSupportPipeline, TABLE_NAME_MAP,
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
                   default=datetime.date(2020, 1, 1))
    p.add_argument("--end", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2023, 12, 31))
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    cfg = DynamicReleaseSupportConfig()
    grid = build_domain_grid(domain)

    pipeline = DynamicReleaseSupportPipeline(domain, cfg)
    tables = pipeline.run(grid, args.start, args.end)

    logger.info("Produced %d tables (%d mapped to Unity Catalog)",
                len(tables),
                sum(1 for t in tables if t in TABLE_NAME_MAP))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            out = args.output_dir / f"{name}.parquet"
            df.to_parquet(out, index=False)
            logger.info("Wrote %s (%d rows) → %s", out, len(df),
                        TABLE_NAME_MAP.get(name, "<unmapped>"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
