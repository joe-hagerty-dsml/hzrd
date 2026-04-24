"""Run the dynamic-release / line-slap support ingestion job.

Materializes the forcing tables (temperature, radiation, wind, humidity)
plus antecedent ice/snow/shedding state required for the downstream
dynamic-release derivation. When real upstream hazard outputs are
unavailable, mock generators are used and every output carries
``_is_mock = True``.

Usage:
    python -m jobs.run_dynamic_release_support_ingestion \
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
from hazard_platform.features.dynamic_release_support.dynamic_release_mock_generator import (  # noqa: E501
    generate_mock_ice_state, generate_mock_shedding_state,
    generate_mock_snow_state,
)
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
    SheddingSupportPipeline,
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

    # 5E precursors produce the harmonized forcings + antecedent snow state
    precursors = SheddingSupportPipeline(
        domain, SheddingSupportConfig(),
    ).run(grid, args.start, args.end)
    tables = dict(precursors)

    # Antecedent hazard state (mock fallback)
    tables["ice_hazard"] = generate_mock_ice_state(
        grid, domain, cfg.mock, args.start, args.end)
    tables["snow_hazard"] = generate_mock_snow_state(
        grid, domain, cfg.mock, args.start, args.end)
    tables["shedding_support"] = generate_mock_shedding_state(
        grid, domain, cfg.mock, args.start, args.end)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            out = args.output_dir / f"{name}.parquet"
            df.to_parquet(out, index=False)
            logger.info("Wrote %s (%d rows)", out, len(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
