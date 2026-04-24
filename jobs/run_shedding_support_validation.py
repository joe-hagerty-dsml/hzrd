"""Run validation for all shedding support precursor tables.

Produces three QA summary frames that match the
``metadata.*_quality_summary`` contract and, optionally, writes them
to parquet for downstream publication to Unity Catalog.

Usage:
    python -m jobs.run_shedding_support_validation \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2020-01-01 --end 2020-01-31 \
        [--output-dir /tmp/shedding_qa]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path

from hazard_platform.config.loader import load_domain_config
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
    SheddingSupportPipeline,
)
from hazard_platform.features.snow_shedding_support.shedding_validation import (
    reports_to_qa_frame, run_shedding_validation,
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
                   default=datetime.date(2020, 1, 31))
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run validation and print a summary.

    Returns:
        Exit code: 0 if every check passed, 1 otherwise.
    """
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    cfg = SheddingSupportConfig()
    grid = build_domain_grid(domain)

    pipeline = SheddingSupportPipeline(domain, cfg)
    tables = pipeline.run(grid, args.start, args.end)
    grouped = run_shedding_validation(tables)

    overall_ok = True
    for group, reports in grouped.items():
        qa_frame = reports_to_qa_frame(reports)
        n_pass = int(qa_frame["passed"].sum())
        n_total = len(qa_frame)
        logger.info("[%s] %d/%d checks passed", group, n_pass, n_total)
        overall_ok = overall_ok and (n_pass == n_total)

        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out = args.output_dir / f"{group}_support_quality_summary.parquet"
            qa_frame.to_parquet(out, index=False)
            logger.info("Wrote %s", out)

    if overall_ok:
        logger.info("All shedding support validation checks passed.")
        return 0
    logger.error("One or more shedding support validation checks failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
