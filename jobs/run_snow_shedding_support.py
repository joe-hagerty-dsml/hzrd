"""Run the Snow Shedding Support Model.

Consumes the precursor tables produced by Section 5E
(:mod:`hazard_platform.features.snow_shedding_support`), runs the full
Section 5F model, and (optionally) writes the gold output as parquet
ready for Delta publishing to
``adanexpr_glade_p.hazards.grid_daily_snow_shedding_support``.

Usage:
    python -m jobs.run_snow_shedding_support \
        --domain-config configs/domain/rhode_island.yaml \
        --start 2020-01-01 --end 2020-03-31 \
        --mode historical \
        [--output-dir /tmp/shedding_model]
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

from hazard_platform.config.loader import load_domain_config
from hazard_platform.features.snow_shedding_support.config import (
    SheddingSupportConfig,
)
from hazard_platform.features.snow_shedding_support.shedding_support_builder import (
    SheddingSupportPipeline,
)
from hazard_platform.hazards.snow_shedding.config import SnowSheddingModelConfig
from hazard_platform.hazards.snow_shedding.shedding_forecast import (
    SnowSheddingForecastPropagator,
)
from hazard_platform.hazards.snow_shedding.shedding_pipeline import (
    SnowSheddingSupportPipeline,
)
from hazard_platform.hazards.snow_shedding.shedding_validation import (
    report_to_qa_frame,
    validate_shedding_model_output,
)
from hazard_platform.spatial.domain import build_domain_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_C = TypeVar("_C", bound=BaseModel)


def _load_cfg(cls: type[_C], path: Path) -> _C:
    """Load a Pydantic config from a YAML file, or default if absent.

    THIS JOB USED TO IGNORE BOTH ITS CONFIG FLAGS. ``--support-config`` and
    ``--model-config`` were parsed, defaulted to real committed paths, and
    then discarded: the body called ``SheddingSupportConfig()`` and
    ``SnowSheddingModelConfig()``, so every value came from the class
    defaults and editing either YAML had no effect whatsoever. A CLI flag is
    an explicit promise that a file is read, which makes this the most
    misleading form of the dead-config defect - worse than the hazard YAMLs
    nothing claimed to load.

    It is wired now, and that is safe to do because both files were measured
    to be field-for-field identical to the defaults they shadowed, so
    nothing moves today. Pydantic ignores unknown keys by default, so a
    stale key stays silent; ``tests/unit/test_hazard_yaml_matches_config.py``
    is what catches a YAML drifting from the model.
    """
    if not path or not Path(path).exists():
        logger.warning("config %s not found; using %s defaults", path,
                       cls.__name__)
        return cls()
    raw = yaml.safe_load(Path(path).read_text())
    if isinstance(raw, dict) and len(raw) == 1:
        inner = next(iter(raw.values()))
        if isinstance(inner, dict):
            raw = inner
    return cls.model_validate(raw)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument("--support-config", type=Path,
                   default=Path("configs/hazards/shedding_support.yaml"))
    p.add_argument("--model-config", type=Path,
                   default=Path("configs/hazards/snow_shedding_model.yaml"))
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
    """Entrypoint for the snow shedding model job."""
    args = _parse_args(argv)

    # ── Build the precursor tables via 5E ──────────────────────────────────
    domain = load_domain_config(args.domain_config)
    support_cfg = _load_cfg(SheddingSupportConfig, args.support_config)
    grid = build_domain_grid(domain)
    pipe5e = SheddingSupportPipeline(domain, support_cfg)
    precursors = pipe5e.run(grid, args.start, args.end)

    # Support (spatial) frame = the canonical grid (grid_cell_id, h3_res*, centroids).
    support_df = grid

    model_cfg = _load_cfg(SnowSheddingModelConfig, args.model_config)

    # ── Run the requested forecast mode ────────────────────────────────────
    if args.mode == "historical":
        model = SnowSheddingSupportPipeline(model_cfg)
        output = model.run(precursors, support_df, source_forcing="historical")
    elif args.mode == "short_term":
        prop = SnowSheddingForecastPropagator(model_cfg)
        latest_load = (
            precursors["antecedent_snow_load_support"]
            .sort_values("date")
            .groupby("h3_index_res9", as_index=False)
            .tail(1)
        )
        output = prop.run_short_term(
            precursors, support_df, initial_load=latest_load,
            horizon_days=args.horizon_days,
        )
    elif args.mode == "long_term":
        prop = SnowSheddingForecastPropagator(model_cfg)
        output = prop.run_long_term(precursors, support_df,
                                    aggregation="monthly")
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # ── Validate ──────────────────────────────────────────────────────────
    if args.mode != "long_term":
        report = validate_shedding_model_output(output)
        qa_frame = report_to_qa_frame(report)
        logger.info(report.summary)
    else:
        qa_frame = None

    # ── Persist ───────────────────────────────────────────────────────────
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_file = args.output_dir / f"snow_shedding_support_{args.mode}.parquet"
        output.to_parquet(out_file, index=False)
        logger.info("Wrote %s (%d rows)", out_file, len(output))
        if qa_frame is not None:
            qa_file = args.output_dir / "shedding_support_quality_summary.parquet"
            qa_frame.to_parquet(qa_file, index=False)
            logger.info("Wrote %s", qa_file)

    return 0 if (qa_frame is None or bool(qa_frame["passed"].all())) else 1


if __name__ == "__main__":
    sys.exit(main())
