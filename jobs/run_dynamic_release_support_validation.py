"""Run validation for the dynamic-release / line-slap precursor tables.

Produces three QA frames corresponding to Section M's metadata contract.

Usage:
    python -m jobs.run_dynamic_release_support_validation \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2020-01-01 --end 2020-01-31 \
        [--output-dir /tmp/dynamic_release_qa]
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
    DynamicReleaseSupportPipeline,
)
from hazard_platform.features.dynamic_release_support.dynamic_release_validation import (  # noqa: E501
    reports_to_qa_frame, run_dynamic_release_validation,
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
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    cfg = DynamicReleaseSupportConfig()
    grid = build_domain_grid(domain)

    pipeline = DynamicReleaseSupportPipeline(domain, cfg)
    tables = pipeline.run(grid, args.start, args.end)
    grouped = run_dynamic_release_validation(tables)

    overall_ok = True
    for group, reports in grouped.items():
        qa = reports_to_qa_frame(reports)
        n_pass = int(qa["passed"].sum())
        logger.info("[%s] %d/%d checks passed", group, n_pass, len(qa))
        overall_ok = overall_ok and (n_pass == len(qa))

        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out = args.output_dir / f"{group}_support_quality_summary.parquet"
            qa.to_parquet(out, index=False)
            logger.info("Wrote %s", out)

    if overall_ok:
        logger.info("All dynamic-release precursor validation checks passed.")
        return 0
    logger.error("Dynamic-release precursor validation failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
