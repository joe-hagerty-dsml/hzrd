"""Run the Line Slap Support Model (Section 5H).

Consumes 5G precursor tables, runs the full 5H model, and optionally writes
the gold output as parquet ready for Delta publishing to
``adanexpr_glade_p.hazards.grid_daily_line_slap_support``.

Usage:
    python -m jobs.run_line_slap_support \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2020-01-01 --end 2020-03-31 \
        --mode historical \
        [--output-dir /tmp/line_slap]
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
from hazard_platform.features.line_slap_support.config import LineSlapModelConfig
from hazard_platform.features.line_slap_support.line_slap_forecast import (
    LineSlapForecastPropagator,
)
from hazard_platform.features.line_slap_support.line_slap_pipeline import (
    LineSlapSupportPipeline,
)
from hazard_platform.features.line_slap_support.line_slap_validation import (
    report_to_qa_frame, validate_line_slap_model_output,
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
    p.add_argument("--model-config", type=Path,
                   default=Path("configs/hazards/line_slap_model.yaml"))
    p.add_argument("--start", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2020, 1, 1))
    p.add_argument("--end", type=lambda s: datetime.date.fromisoformat(s),
                   default=datetime.date(2020, 3, 31))
    p.add_argument("--mode", default="historical",
                   choices=("historical", "short_term", "long_term"))
    p.add_argument("--horizon-days", type=int, default=7)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)
    grid = build_domain_grid(domain)

    # ── Build 5G precursors ────────────────────────────────────────────────
    precursors = DynamicReleaseSupportPipeline(
        domain, DynamicReleaseSupportConfig(),
    ).run(grid, args.start, args.end)

    model_cfg = LineSlapModelConfig()

    # ── Run selected mode ─────────────────────────────────────────────────
    if args.mode == "historical":
        pipe = LineSlapSupportPipeline(model_cfg)
        output = pipe.run(precursors, grid, source_forcing="historical")
    elif args.mode == "short_term":
        prop = LineSlapForecastPropagator(model_cfg)
        ice_latest = (
            precursors["ice_hazard"].sort_values("date")
            .groupby("h3_index_res9", as_index=False).tail(1)
        )
        snow_latest = (
            precursors["snow_hazard"].sort_values("date")
            .groupby("h3_index_res9", as_index=False).tail(1)
        )
        output = prop.run_short_term(
            precursors, grid,
            initial_ice=ice_latest, initial_snow=snow_latest,
            horizon_days=args.horizon_days,
        )
    elif args.mode == "long_term":
        prop = LineSlapForecastPropagator(model_cfg)
        output = prop.run_long_term(precursors, grid, aggregation="monthly")
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # ── Validate + persist ─────────────────────────────────────────────────
    qa_frame = None
    if args.mode != "long_term":
        report = validate_line_slap_model_output(output)
        qa_frame = report_to_qa_frame(report)
        logger.info(report.summary)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_file = args.output_dir / f"line_slap_support_{args.mode}.parquet"
        output.to_parquet(out_file, index=False)
        logger.info("Wrote %s (%d rows)", out_file, len(output))
        if qa_frame is not None:
            qa_file = args.output_dir / "line_slap_support_quality_summary.parquet"
            qa_frame.to_parquet(qa_file, index=False)
            logger.info("Wrote %s", qa_file)

    return 0 if (qa_frame is None or bool(qa_frame["passed"].all())) else 1


if __name__ == "__main__":
    sys.exit(main())
