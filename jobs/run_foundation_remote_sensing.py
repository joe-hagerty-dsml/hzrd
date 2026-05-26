"""Run the Observation / Remote Sensing Fusion framework (Phase 5d).

Development/testing harness: builds a canonical grid from a domain config and
runs :class:`RemoteSensingFrameworkPipeline`. With ``--demo-observations`` it
synthesizes a multi-sensor NDVI observation set (two sensors, partial cloud
cover) so the observation / quality / fusion tables are populated; otherwise
only the sensor registry is emitted.

Usage::

    python -m jobs.run_foundation_remote_sensing \
        --domain-config configs/domain/rhode_island.yaml \
        [--demo-observations] [--n-cells 200] [--n-days 32] \
        [--output-dir /tmp/foundation_remote_sensing]

Production deployment replaces the synthetic observations with Spark reads of
ingested granules from the silver Unity Catalog tables.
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
from hazard_platform.foundation.remote_sensing import (
    RemoteSensingFrameworkConfig,
    RemoteSensingFrameworkPipeline,
    ingest_observation_frame,
)
from hazard_platform.spatial.domain import build_domain_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _synthesize_observations(grid: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Two NDVI sensors over a subset of cells, with random cloud gaps."""
    rng = np.random.default_rng(11)
    cells = grid.head(min(len(grid), 200)).reset_index(drop=True)
    dates = pd.date_range("2025-06-01", periods=n_days, freq="D")
    frames = []
    for sensor, product, base_conf in [
        ("MODIS", "MOD13Q1", "good"),
        ("Sentinel-2", "S2_L2A", "good"),
    ]:
        recs = []
        for _, cell in cells.iterrows():
            seasonal = 0.6 + 0.2 * np.cos(np.linspace(0, np.pi, n_days))
            for d, ndvi in zip(dates, seasonal, strict=True):
                cloud = int(rng.random() < 0.25)
                recs.append(
                    {
                        "h3_index_res9": cell["h3_index_res9"],
                        "centroid_lat": cell["centroid_lat"],
                        "centroid_lon": cell["centroid_lon"],
                        "date": d.date(),
                        "variable": "ndvi",
                        "observation_value": round(float(ndvi + rng.normal(0, 0.03)), 4),
                        "retrieval_quality": base_conf,
                        "cloud_flag": cloud,
                    }
                )
        raw = pd.DataFrame(recs)
        frames.append(ingest_observation_frame(raw, source_sensor=sensor, source_product=product))
    return pd.concat(frames, ignore_index=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-config", required=True, type=Path)
    p.add_argument(
        "--snapshot-date",
        type=lambda s: datetime.date.fromisoformat(s),
        default=datetime.date.today(),
    )
    p.add_argument("--demo-observations", action="store_true")
    p.add_argument("--n-days", type=int, default=32)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the domain grid and run the remote sensing pipeline."""
    args = _parse_args(argv)
    domain = load_domain_config(args.domain_config)

    grid = build_domain_grid(domain)
    logger.info("Built grid with %d cells", len(grid))

    observations = None
    if args.demo_observations:
        observations = _synthesize_observations(grid, args.n_days)
        logger.info("Synthesized %d observations across 2 sensors", len(observations))

    pipeline = RemoteSensingFrameworkPipeline(RemoteSensingFrameworkConfig())
    outputs = pipeline.run(
        grid,
        observations=observations,
        composite_window="8d" if args.demo_observations else None,
        snapshot_date=pd.Timestamp(args.snapshot_date),
    )

    logger.info("Produced %d foundation.remote_sensing_* tables", len(outputs))
    for name, df in outputs.items():
        logger.info("  foundation.%s: %d rows, %d cols", name, len(df), len(df.columns))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in outputs.items():
            out_path = args.output_dir / f"{name}.parquet"
            df.to_parquet(out_path, index=False)
            logger.info("Wrote %s", out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
